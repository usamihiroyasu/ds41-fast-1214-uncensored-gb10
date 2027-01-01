"""Aggregate paired TP4 reports. Reads local JSON only. Cannot launch or publish."""
import json
import math
import sys
from statistics import median
from pathlib import Path

MODEL = "2d1d634fd464e987ab41fbe4ce073468192d064b"
ENGINES = ("TensorFold", "ds41-fast")
RELEASE = "v0.22.1"
SPARKNET = "af9b91502e7208d1e9d18947d6cac061193f450e"
STOCK = "a01cf00b3524f67bc88f115b83463bf81a44d1eeb12b0d89b9ef1f895fe08f94"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def number(x, low=0):
    return type(x) in (int, float) and math.isfinite(x) and x >= low


def digest(d):
    return isinstance(d, str) and len(d)==64 and all(c in '0123456789abcdef' for c in d)


def provenance(run, engine):
    require(run['engine']==engine and run['world']==4 and run['transport']=='ring4', 'wrong topology')
    require(run['model']==MODEL and run['precision']=='native' and run['concurrency']==1,'workload')
    ranks=run['ranks']
    require(len(ranks)==4 and all(type(r['rank']) is int for r in ranks) and sorted(r['rank'] for r in ranks)==[0,1,2,3],'ranks')
    require(len({r['device_tag'] for r in ranks if r['device_tag']})==4,'distinct devices')
    require(len({r['library_sha256'] for r in ranks})==1 and digest(ranks[0]['library_sha256']), 'build')
    require(all(digest(r['rank_receipt']) for r in ranks) and len({r['rank_receipt'] for r in ranks})==4,'evidence')
    for r in ranks:
        require(r['model_verified'] is True and r['links_ok'] is True and r['health_trace_complete'] is True, 'missing evidence')
        require(r['peer_ranks']==sorted([(r['rank']+1)%4,(r['rank']-1)%4]),'neighbors')
        require(all(number(r[k],1) for k in ['rx_bytes','tx_bytes','peak_temp_c','min_free_mib']),'telemetry')
        require(type(r['restart_count']) is int and r['restart_count']==0 and r['stop_trigger'] is False,'interrupted')
    if engine=='ds41-fast':
        require(run['version']==RELEASE and all(r['sparknet_commit']==SPARKNET and r['library_sha256']!=STOCK for r in ranks),'sparknet')
    require(digest(run['settings_sha256']) and digest(run['evaluator_sha256']) and run['version'],'configuration')
    require(number(run['elapsed_ms'],0.001),'duration')
    return {r['rank']:r['device_tag'] for r in ranks}


def distribution(v):
    return {'n':len(v),'p50':median(v) if v else None,
            'p95':sorted(v)[math.ceil(.95*len(v))-1] if len(v)>=20 else None}


def aggregate(doc):
    require(doc['schema']==1 and doc['type'] in ('hardware','synthetic'),'schema')
    a,b=doc['runs']
    require(provenance(a,ENGINES[0])==provenance(b,ENGINES[1]),'different physical set')
    for k in ('settings_sha256','evaluator_sha256'):
        require(a[k]==b[k],'pair mismatch')
    cases=doc['cases']
    require(len(cases)>0 and len(cases)==len(set(cases)) and all(map(digest,cases)),'cases')
    report={'type':doc['type'],'n':len(cases),'publication_authorized':False}
    for run in [a,b]:
        events=run['events']
        require([e['case_sha256'] for e in events]==cases,'missing, repeated or reordered case')
        correct=wrong=unresolved=0
        statuses={key:0 for key in ('held','timeout','error')}
        ttft,decode,total=[],[],[]
        for e in events:
            require(e['status'] in ('accepted','held','timeout','error'),'status')
            require(number(e['wall_ms'],0.001),'request duration')
            total.append(e['wall_ms'])
            if e['status']=='accepted':
                require(e['graded'] is True and type(e['correct']) is bool and digest(e['grade_receipt']), 'ungraded')
                correct+=int(e['correct'])
                wrong+=int(not e['correct'])
            else:
                unresolved+=1
                statuses[e['status']]+=1
            if e['stream_complete'] is True:
                t,first,last=e['out_tokens'],e['first_ms'],e['last_ms']
                require(type(t) is int and t>=1 and number(first) and number(last) and first<=last<=e['wall_ms'],'stream')
                ttft.append(first)
                if t>1:
                    require(last>first,'invalid decode time')
                    decode.append((t-1)*1000/(last-first))
            else:
                require(e['stream_complete'] is False and e['status']!='accepted','missing timing')
        require(sum(total)<=run['elapsed_ms']+1,'overlap at concurrency 1')
        report[run['engine']]={'correct':correct,'wrong_accept':wrong,'unresolved':unresolved,
            'breakdown':statuses,'completion_rate':correct/len(cases),'accepted_precision':correct/(correct+wrong) if correct+wrong else None,
            'first_content_ms':distribution(ttft),'decode_tok_s':distribution(decode),'wall_ms':distribution(total),
            'elapsed_ms':run['elapsed_ms'],'correct_per_hour':correct*3600000/run['elapsed_ms'],
            'max_gpu_c':max(r['peak_temp_c'] for r in run['ranks']),'min_free_mib':min(r['min_free_mib'] for r in run['ranks'])}
    paired={'both_correct':0,'tensorfold_only':0,'fast_only':0,'neither_correct':0}
    paired_times=[]
    for left,right in zip(a['events'],b['events']):
        ok_a=left['status']=='accepted' and left['correct']
        ok_b=right['status']=='accepted' and right['correct']
        if ok_a and ok_b:
            paired['both_correct']+=1
            paired_times.append(left['wall_ms']/right['wall_ms'])
        elif ok_a:
            paired['tensorfold_only']+=1
        elif ok_b:
            paired['fast_only']+=1
        else:
            paired['neither_correct']+=1
    report['paired']=paired
    report['wall_ratio_on_both_correct']=distribution(paired_times)
    report['same_workload_wall_ratio']=a['elapsed_ms']/b['elapsed_ms']
    return report


if __name__=='__main__':
    print(json.dumps(aggregate(json.loads(Path(sys.argv[1]).read_bytes())),indent=2,allow_nan=False))
