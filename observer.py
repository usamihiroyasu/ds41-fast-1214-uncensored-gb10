"""Replay a sequence of four-rank observations, retaining the first anomaly."""
import json
import sys
from metrics import number, require

RANKS = set(range(4))


def evaluate(current, previous=None):
    require(len(current)==4 and all(type(x['rank']) is int for x in current) and
            {x['rank'] for x in current}==RANKS, 'rank set')
    before = {x['rank']: x for x in previous or []}
    require(previous is None or (len(previous)==4 and set(before)==RANKS),'previous rank set')
    require(len({x['device_tag'] for x in current})==4,'device identities')
    for row in current:
        r=row['rank']
        require(row['device_tag'] and row['boot_tag'] and row['process_tag'], 'missing identity')
        require(number(row['received_s']) and number(row['time_s']) and
                0<=row['received_s']-row['time_s']<=10,'stale')
        require(number(row['temp_c'],1) and number(row['free_mib'],0),'sample')
        require(row['link_ok'] is True and row['peers']==sorted([(r-1)%4,(r+1)%4]), 'link')
        for key in ('throttle','power_brake','oom','foreign_job','stop','numerical_fault'):
            require(row[key] is False,key)
        for key in ('link_drops','packet_errors','restarts'):
            require(type(row[key]) is int and row[key]>=0,key)
        require(row['free_mib']>5632,'memory margin')
        require(row['temp_c']<85,'single hot sample')
        if previous is not None:
            old=before[r]
            for key in ('device_tag','boot_tag','process_tag','link_drops','packet_errors','restarts'):
                require(row[key]==old[key],key+' changed')
            require(0<row['time_s']-old['time_s']<=10,'sample gap')
            require(row['received_s']>=old['received_s'],'late delivery')
            require(min(row['temp_c'],old['temp_c'])<84,'two hot samples')
    require(max(row['time_s'] for row in current)-min(row['time_s'] for row in current)<=5,'rank skew')
    require(max(row['received_s'] for row in current)-min(row['time_s'] for row in current)<=10,'stale frame')


def replay(lines):
    previous=None
    total=0
    try:
        for total,line in enumerate(lines,1):
            frame=json.loads(line)
            evaluate(frame,previous)
            previous=frame
        require(total>=2,'insufficient frames')
    except (ValueError,KeyError,TypeError,IndexError) as e:
        return dict(status='hold',frame=total,reason=str(e)[:100])
    return dict(status='observed',frames=total)


if __name__=='__main__':
    result=replay(sys.stdin)
    print(json.dumps(result))
    raise SystemExit(1 if result['status']=='hold' else 0)
