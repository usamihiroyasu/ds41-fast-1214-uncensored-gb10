import json
import unittest
from observer import replay


def frames(times=(0,5,10)):
    return [[dict(rank=r,device_tag=str(r),boot_tag='a',process_tag='p',time_s=t,
        received_s=t+1,free_mib=12000,temp_c=55,throttle=False,oom=False,power_brake=False,
        stop=False,numerical_fault=False,link_ok=True,foreign_job=False,
        link_drops=4,packet_errors=0,restarts=0,peers=sorted([(r-1)%4,(r+1)%4]))
        for r in range(4)] for t in times]


def run(rows):
    return replay(map(json.dumps,rows))


class Monitor(unittest.TestCase):
    def test_missing(self):
        self.assertEqual(run(frames())['status'],'observed')
        self.assertEqual(run([])['status'],'hold')
        data=frames()
        data[1].pop()
        self.assertEqual(run(data)['frame'],2)
        for times in [(0,11),(0,0),(0,10,2)]:
            self.assertEqual(run(frames(times))['status'],'hold')
    def test_first_fault(self):
        rows=frames()
        for name,val in [('boot_tag','b'),('packet_errors',1),('link_drops',0),('stop',True),
                         ('temp_c',85),('throttle',True),('link_ok',False),('free_mib',5632),
                         ('received_s',17),('device_tag','3'),('oom',None),('power_brake',True)]:
            with self.subTest(name=name):
                rows=frames()
                rows[1][2][name]=val
                self.assertEqual(run(rows)['frame'],2)
        rows=frames()
        rows[0][1]['temp_c']=84
        self.assertEqual(run(rows)['status'],'observed')
        rows[1][1]['temp_c']=84
        self.assertEqual(run(rows)['reason'],'two hot samples')
