import json
from pathlib import Path
import numpy as np

p=Path(__file__).resolve().parent
rows=json.loads((p/'confirmation_results.json').read_text())
methods=sorted(set(r['method'] for r in rows))
summary={}
for key in methods:
    group=[r for r in rows if r['method']==key]
    def aggregate(subset):
        alarms=[r['false_alarm'] for r in subset if r['false_alarm'] is not None]
        delays=[r['delay'] for r in subset if r['delay'] is not None]
        increments=[r['event_rmse'] for r in subset if r['event_rmse'] is not None]
        return dict(n=len(subset),mean_rmse=np.mean([r['rmse'] for r in subset]),
                    post=np.mean([r['post'] for r in subset]),f1=np.mean([r['f1'] for r in subset]),
                    alarm_count=sum(alarms),alarm_eligible=len(alarms),delay_eligible=len(delays),
                    censored=delays.count(12),delay=np.mean(delays) if delays else None,
                    event=np.mean(increments) if increments else None,
                    fit_seconds=np.mean([r['fit_seconds'] for r in subset]))
    summary[key]={'all':aggregate(group)}
    for field in ('noise_jump','outage','binary_truth','input_sd'):
        for val in sorted(set(r[field] for r in group)):
            summary[key][f'{field}={val}']=aggregate([r for r in group if r[field]==val])
    for binary in (False,True):
        for sd in (0.,.3):
            for outage in (False,True):
                for jump in (False,True):
                    cell=[r for r in group if (r['binary_truth'],r['input_sd'],r['outage'],r['noise_jump'])==(binary,sd,outage,jump)]
                    assert len(cell)==8
                    summary[key][f'cell_{int(binary)}_{sd}_{int(outage)}_{int(jump)}']=aggregate(cell)
    delta=[]
    for seed in sorted(set(r['seed'] for r in group)):
        ours=[r['rmse'] for r in rows if r['method']=='proposed' and r['seed']==seed]
        theirs=[r['rmse'] for r in group if r['seed']==seed]
        delta.append(np.mean(ours)-np.mean(theirs))
    summary[key]['paired']={'proposed_lower':sum(int(d<0) for d in delta),'mean_diff':np.mean(delta),'min':min(delta),'max':max(delta)}
    print(key,summary[key]['all'], summary[key]['paired'])
    print('stable/noise risk and alarms',[(summary[key]['noise_jump='+v]['alarm_count'],summary[key]['noise_jump='+v]['alarm_eligible']) for v in ('False','True')])
(p/'confirmation_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
