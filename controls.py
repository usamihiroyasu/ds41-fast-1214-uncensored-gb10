"""Frozen diagnostic design. No GPU, no persistent weights, no client credentials."""
import json, math, hashlib, struct, sys
from pathlib import Path
import numpy as np
EXPECTED = json.loads(Path(__file__).with_name('controls.json').read_bytes())
import projection as p

base = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
rev = '1589ebaad349c28fa53ee02584ff0b48c1728522'
# Each of the four 2048-column quarters contains 64 blocks of 32.
# Hit both ends of every block in 64 rows. Max 2 products per quarter.
pairs = tuple(tuple((q*2048 + 32*b + i, (1 if i==0 else -1)*(-1)**(q+b))
                    for q in range(4) for i in (0,31)) for b in range(64))
# Deterministic dense vectors. Compare both ends of each 128-row output tile.
dense = tuple(tuple((k, c) for k,c in enumerate(vec)) for vec in (
      [1]*8192, [(-1)**k for k in range(8192)],
      [1 if (k*0x9e3779b1) & (1<<31) else -1 for k in range(8192)]))
outs=tuple(i for b in range(40) for i in (128*b,128*b+127))
def layout(rows):
    cols={k for row in rows for k,c in row}
    return dict(rows=len(rows),columns=len(cols),blocks=len({k//32 for k in cols}))

def get_original():
    old_url=p.URL
    p.URL=f'https://huggingface.co/{base}/resolve/{rev}/{p.SHARD}'
    try:
        n=int.from_bytes(p.byte_range(0,8),'little')
        assert 0<n<2**20
        info=json.loads(p.byte_range(8,n+8))
        out=[]
        for name,dtype,shape in [('weight','F8_E4M3',[5120,8192]),('scale','F8_E8M0',[160,256])]:
            field=info['layers.12.attn.wo_b.'+name]
            a,b=field['data_offsets']
            assert field['dtype']==dtype and field['shape']==shape and b-a==math.prod(shape)
            out.append(p.byte_range(n+8+a,n+8+b))
        assert 255 not in out[1]
        return tuple(out)
    finally:
        p.URL=old_url

def run(w,ws,rows,ns):
    # decode into exact units of 2^-9 without using the scalar implementation
    code=np.frombuffer(w,dtype=np.uint8).reshape(5120,8192)
    scales=np.frombuffer(ws,dtype=np.uint8).reshape(160,256).astype('int32')-127
    out={k:[] for k in ('normal','first_only','drop_lane_1','drop_last_quarter','flat_sum')}
    ns=np.array(ns)
    for row in rows:
        x=np.zeros((len(ns),4),np.float64)
        first=x.copy()
        omit=x.copy()
        for q in range(4):
            terms=[(k,c) for k,c in row if k//2048==q]
            if not terms: continue
            ix=np.array([k for k,c in terms])
            values=code[ns[:,None],ix].astype(np.int64)
            exp=(values>>3)&15
            frac=values&7
            assert not np.any((values&127)==127)
            units=np.where(exp==0,frac,(8+frac)<<np.maximum(exp-1,0))
            signed=np.where(values>127,-units,units)
            powers=scales[ns[:,None]//32,ix//32]-9
            # Exact products and sums in binary64 for these dyadic coefficients.
            spread=int(powers.max())-int(powers.min())
            assert 18+spread+2+math.ceil(math.log2(len(row))) < 53
            vals=np.ldexp(signed.astype(np.float64),powers)*[c for k,c in terms]
            x[:,q]=vals.sum(axis=1)
            first[:,q]=vals[:,0]
            omit[:,q]=vals[:,ix%32!=1].sum(axis=1)
        def grouped(arr):
            a,b,c,d=arr.astype('<f4').T
            return (a+b)+(c+d)
        for key,values in [('normal',grouped(x)),('first_only',grouped(first)),
                ('drop_lane_1',grouped(omit)),('drop_last_quarter',grouped(x*[1,1,1,0])),
                ('flat_sum',x.sum(axis=1).astype('<f4'))]:
            values[values==0]=0
            assert np.isfinite(values).all()
            u=values.view('<u4')
            out[key].append(((u+32767+((u>>16)&1))>>16).astype('<u2'))
    for k in out:out[k]=np.array(out[k])
    return out

def dif(a,b):
    v=a!=b
    return dict(words=int(np.count_nonzero(v)),rows=int(v.any(axis=1).sum()))

def main():
    w,ws=p.fetch_weights()
    original=get_original()
    assert [p.sha(v) for v in original] == EXPECTED['original_sha']
    res=dict(cpu_only=True,source=p.PINS['source_revision'],base=rev,
        original_sha=[p.sha(x) for x in original],
        current_sha=[p.sha(w),p.sha(ws)],cases={})
    for name,rows,ns in [('original_9',p.ROWS,range(5120)),('paired_64',pairs,range(5120)),('dense_3',dense,outs)]:
        y=run(w,ws,rows,ns)
        good=y.pop('normal')
        digest=p.sha(good.tobytes())
        if name=='original_9':
            assert good.tobytes()==p.reference(w,ws)
            assert digest==p.PINS['GPU_BF16_digest']
        baseline=run(*original,rows,ns)['normal']
        if name=='original_9':assert baseline.tobytes()==p.reference(*original)
        res['cases'][name]=dict(**layout(rows),count=int(good.size),digest=digest,base_digest=p.sha(baseline.tobytes()),
           different_from_base=dif(good,baseline),controls={k:dif(good,v) for k,v in y.items()})
    assert res == EXPECTED, 'Probe results disagree with the pinned fixture'
    print(json.dumps(res,indent=2))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Do not disable checks')
    if sys.argv[1:] != ['--fetch']: raise SystemExit('Use --fetch to request the two checkpoints from Hugging Face')
    main()
