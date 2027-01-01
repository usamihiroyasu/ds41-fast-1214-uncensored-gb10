import unittest
import json
from pathlib import Path
from packcheck import HEADER, ENTRY, checksum, layout, REVISION


def mock(rank=0, names=(b's',b'w'), off=65792):
    key=bytes(32)
    head=HEADER.pack(b'DS41PACK',1,rank,4,15,2,112,65536,131072,key,bytes(24))
    x=[5,1,2,0,1,1024,0,0]
    table=ENTRY.pack(names[0],*x,65536,256,1024,key)+ENTRY.pack(names[1],2,1,2,0,2,2,0,0,off,4,4,key)
    ref=dict(entries=2,index=key.hex(),changes={'s':dict(meta=x,bytes=1024,size=257,logical='ab'*32)})
    return head,table,0,131072,ref


class Pack(unittest.TestCase):
    def test_relocate(self):
        v,_=layout(*mock())
        self.assertEqual(v['crossings'],['s'])
        self.assertEqual(v['entries_relocated'],1)
        self.assertEqual(v['planned_bytes'],131072)
        h,t,_,_,_=mock()
        self.assertEqual(v['table_sha256'],checksum(h+t))
        self.assertNotEqual(v['planned_sha256'],v['table_sha256'])
        # Construct the expected new table independently.
        t=ENTRY.pack(b's',5,1,2,0,1,1024,0,0,65536,257,1024,bytes.fromhex('ab'*32))+ENTRY.pack(
                b'w',2,1,2,0,2,2,0,0,66048,4,4,bytes(32))
        self.assertEqual(v['planned_sha256'],checksum(h+t))
    def test_reject(self):
        for case in [mock(rank=2),mock(names=(b's',b's')),mock(off=65536),mock(off=65793),
                     mock(names=(b'x',b'w'))]:
            self.assertRaises(ValueError,layout,*case)
        h,t,r,n,p=mock()
        self.assertRaises(ValueError,layout,h,t[:-1],r,n,p)
        self.assertRaises(ValueError,layout,h,t,r,n-1,p)
    def test_rank_specific(self):
        obj=json.loads(Path(__file__).with_name('tp4.json').read_bytes())
        self.assertEqual(obj['revision'],REVISION)
        ranks=obj['ranks']
        self.assertEqual(len({d['target']for d in ranks}),4)
        for k in ranks[0]['changes']:
            self.assertEqual(len({d['changes'][k]['logical']for d in ranks}),1 if '.attn.' in k else 4)

class Payload(unittest.TestCase):
    def test_file(self):
        import tempfile
        from packcheck import verify_file
        h,t,r,n,p=mock()
        v,_=layout(h,t,r,n,p)
        p.update(base=v['table_sha256'],target=v['planned_sha256'])
        p['changes']['s']['stored']=checksum(bytes(257))
        with tempfile.TemporaryDirectory() as root:
            target=Path(root)/'rank0.ds41'
            with target.open('wb') as f:
                f.write(h+t)
                f.truncate(n)
            old=verify_file(target,r,p)
            self.assertEqual((old['checked_payloads'],old['delta_verified']),(0,False))
            rows=[list(x) for x in ENTRY.iter_unpack(t)]
            rows[0][10]=257
            rows[0][-1]=bytes.fromhex('ab'*32)
            rows[1][9]=66048
            with target.open('r+b') as f:
                f.write(h+b''.join(ENTRY.pack(*x)for x in rows))
            self.assertTrue(verify_file(target,r,p)['delta_verified'])
            with target.open('r+b') as f:
                f.seek(65536)
                f.write(b'x')
            with self.assertRaisesRegex(ValueError,'payload mismatch'):
                verify_file(target,r,p)
            with target.open('r+b') as f:
                f.truncate(n-1)
            with self.assertRaisesRegex(ValueError,'header'):
                verify_file(target,r,p)
