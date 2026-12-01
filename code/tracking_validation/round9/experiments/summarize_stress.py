"""Aggregate outcomes over the common pre-event risk set in each estimator pair."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
rows=json.loads((root/'results.json').read_text())
report={}
for regime in sorted({r['regime'] for r in rows}):
    data={(r['seed'],r['input_sd'],r['outage'],r['method']):r for r in rows if r['regime']==regime}
    report[regime]={}
    for method in ('nominal','common','known_cov','kf_nominal','kf_common'):
        selected=[r for r in data.values() if r['method']==method]
        def eligible(r):
            prefix='kf_' if method.startswith('kf_') else ''
            key=(r['seed'],r['input_sd'],r['outage'])
            return all(data[(*key,prefix+x)]['risk'] for x in ('nominal','common'))
        risk=[r for r in selected if eligible(r) and r['risk']]
        alarms=[r['false_alarm'] for r in risk if not r['outage']]
        delays=[r['delay'] for r in risk if r['outage']]
        result=dict(rmse=float(np.mean([r['rmse'] for r in selected])),
                    post_rmse=float(np.mean([r['post'] for r in selected])),
                    alarms=sum(alarms),eligible_stable=len(alarms),
                    delay=float(np.mean(delays)),misses=delays.count(12),eligible_outages=len(delays),
                    ratio=float(np.mean([r['scale_ratio'] for r in selected])),
                    expected_ratio=selected[0]['expected_ratio'],
                    capped=sum(r['capped'] or 0 for r in selected))
        report[regime][method]=result
    for prefix in ('','kf_'):
        diffs=[float(np.mean([data[(s,sd,o,prefix+'common')]['post']-data[(s,sd,o,prefix+'nominal')]['post']
                             for sd in (0.,.3) for o in (False,True)])) for s in range(6120301,6120309)]
        report[regime][prefix+'paired_post_rmse_differences']=diffs
(root/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
for regime,entry in report.items():
    print(regime, [(m,round(entry[m]['post_rmse'],4),entry[m]['alarms'],entry[m]['eligible_stable'],round(entry[m]['delay'],2)) for m in ('nominal','common','known_cov','kf_nominal','kf_common')])
