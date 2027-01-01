import unittest
from hashlib import sha256
from metrics import aggregate,ENGINES,RELEASE,MODEL,SPARKNET,STOCK
def sha(s): return sha256(str(s).encode()).hexdigest()

def sample():
    cases=[sha(i) for i in range(3)]
    runs=[]
    for name in ENGINES:
        ranks=[dict(rank=i,device_tag=str(i),library_sha256=sha(name),rank_receipt=sha((name,i)),
            model_verified=True,links_ok=True,health_trace_complete=True,peer_ranks=sorted([(i+1)%4,(i-1)%4]),
            rx_bytes=50,tx_bytes=10,peak_temp_c=42,min_free_mib=28000,restart_count=0,stop_trigger=False,
            sparknet_commit=SPARKNET) for i in range(4)]
        events=[dict(case_sha256=c,status='timeout' if i==2 else 'accepted',graded=i<2,correct=i==0,
            wall_ms=1200,stream_complete=i<2,first_ms=100,last_ms=1100,out_tokens=11,grade_receipt=sha(c)) for i,c in enumerate(cases)]
        runs.append(dict(engine=name,world=4,transport='ring4',model=MODEL,precision='native',concurrency=1,
                 ranks=ranks,events=events,version=RELEASE if name==ENGINES[1] else 'fixture',elapsed_ms=4000,
                 settings_sha256=sha('settings'),evaluator_sha256=sha('evaluation')))
    return dict(schema=1,type='synthetic',cases=cases,runs=runs)

class Test(unittest.TestCase):
    def test_accounting(self):
        o=aggregate(sample()); self.assertFalse(o['publication_authorized'])
        a=o[ENGINES[0]]
        self.assertEqual((a['correct'],a['wrong_accept'],a['unresolved']),(1,1,1))
        self.assertEqual(a['decode_tok_s'],{'n':2,'p50':10,'p95':None})
        self.assertEqual(a['completion_rate'],1/3)
        self.assertEqual(a['accepted_precision'],0.5)
        self.assertEqual(a['wall_ms']['n'],3)
    def test_reject(self):
        for field,value in [('rank',2),('device_tag','3'),('library_sha256',sha('other')),
           ('health_trace_complete',False),('links_ok',False),('rx_bytes',0),('peer_ranks',[1,2]),
           ('restart_count',1),('stop_trigger',True),('sparknet_commit','different')]:
            with self.subTest(field=field):
                x=sample();x['runs'][1]['ranks'][0][field]=value
                self.assertRaises(ValueError,aggregate,x)
        x=sample()
        for r in x['runs'][1]['ranks']:r['library_sha256']=STOCK
        self.assertRaises(ValueError,aggregate,x)
        for field,value in [('world',1),('model','base'),('elapsed_ms',1),('settings_sha256',sha('other')),('events',[])]:
            x=sample();x['runs'][1][field]=value
            self.assertRaises(ValueError,aggregate,x)
        for field,value in [('graded',False),('case_sha256',sha('other')),('last_ms',float('nan')),('stream_complete',False)]:
            x=sample();x['runs'][1]['events'][0][field]=value
            self.assertRaises(ValueError,aggregate,x)


class Pairs(unittest.TestCase):
    def test_different_cases_same_average(self):
        s=sample()
        s['runs'][1]['events'][0]['correct']=False
        s['runs'][1]['events'][1]['correct']=True
        r=aggregate(s)
        self.assertEqual(r['paired'],dict(both_correct=0,fast_only=1,tensorfold_only=1,neither_correct=1))
        self.assertIsNone(r['wall_ratio_on_both_correct']['p50'])
        self.assertEqual(r['ds41-fast']['breakdown'],dict(held=0,timeout=1,error=0))
    def test_joint_timing(self):
        s=sample()
        s['runs'][1]['events'][0]['wall_ms']=1500
        r=aggregate(s)
        self.assertEqual(r['wall_ratio_on_both_correct'],dict(n=1,p50=0.8,p95=None))

if __name__=='__main__': unittest.main()
