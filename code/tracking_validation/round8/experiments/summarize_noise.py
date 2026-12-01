"""Summarize the separate, fixed noise-scale follow-up with paired eligibility."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
datasets={tag:json.loads((ROOT/f'noise_{tag}.json').read_text()) for tag in ('nominal','estimated')}
out={}
for tag,rows in datasets.items():
    out[tag]={}
    for method in sorted({r['method'] for r in rows}):
        group=[r for r in rows if r['method']==method]
        counts=[]
        for jump in (False,True):
            alarms=[r['false_alarm'] for r in group if r['noise_jump']==jump and r['false_alarm'] is not None]
            counts.append([sum(alarms),len(alarms)])
        delays=[r['delay'] for r in group if r['delay'] is not None]
        out[tag][method]=dict(stable_noise=counts[0],raised_noise=counts[1],eligible=len(delays),
                              capped_delay=np.mean(delays),misses=delays.count(12),rmse=np.mean([r['rmse'] for r in group]))
before=[r for r in datasets['nominal'] if r['method']=='proposed']
after=[r for r in datasets['estimated'] if r['method']=='proposed']
for a,b in zip(before,after):
    assert all(a[k]==b[k] for k in ('seed','binary_truth','input_sd','outage','noise_jump','risk'))
out['paired_seed_rmse_improvement']=[np.mean([a['rmse']-b['rmse'] for a,b in zip(before,after) if a['seed']==seed])
                                    for seed in sorted({r['seed'] for r in before})]
(ROOT/'noise_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
