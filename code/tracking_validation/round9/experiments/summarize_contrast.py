"""Paired follow-up comparisons with a common eligibility set."""
import json
from pathlib import Path
import numpy as np
from noise_stress import REGIMES

root=Path(__file__).resolve().parent
rows=json.loads((root/'contrast_results.json').read_text())
summary={}
for regime in REGIMES:
    table={(r['seed'],r['input_sd'],r['outage'],r['method']):r for r in rows if r['regime']==regime}
    summary[regime]={}
    for method in sorted({key[-1] for key in table}):
        prefix='kf_' if method.startswith('kf_') else ''
        group=[v for k,v in table.items() if k[-1]==method]
        def eligible(r):
            key=(r['seed'],r['input_sd'],r['outage'])
            return r['risk'] and all(table[(*key,prefix+m)]['risk'] for m in ('nominal','common','contrast'))
        alarms=[x['false_alarm'] for x in group if eligible(x) and not x['outage']]
        delays=[x['delay'] for x in group if eligible(x) and x['outage']]
        summary[regime][method]=dict(rmse=np.mean([x['rmse'] for x in group]),post=np.mean([x['post'] for x in group]),
                 alarms=sum(alarms),n_stable=len(alarms),delay=np.mean(delays),misses=delays.count(12),
                 n_out=len(delays),ratio=None if method=='known_cov' else np.mean([x['ratio'] for x in group]),
                 cap=sum(x['capped'] or 0 for x in group))
    for prefix in ('','kf_'):
        summary[regime][prefix+'seed_delta']=[np.mean([table[(seed,sd,o,prefix+'contrast')]['post']-
                  table[(seed,sd,o,prefix+'common')]['post'] for sd in (0.,.3) for o in (False,True)])
                  for seed in range(6120401,6120409)]
    print(regime,[(m,round(summary[regime][m]['post'],4),summary[regime][m]['alarms'],
          summary[regime][m]['n_stable'],round(summary[regime][m]['delay'],2),summary[regime][m]['misses'],
          summary[regime][m]['n_out']) for m in ('nominal','common','contrast','kf_contrast','known_cov')])
(root/'contrast_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
