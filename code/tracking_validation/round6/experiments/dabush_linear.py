"""Small independent pilot of the 20-node Lin setting of Dabush et al., Sec. IV."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits


def trial(seed, r, model):
    rng = np.random.default_rng(seed)
    obj, B = r.structure(20)
    m = obj.m
    tracker = r.OldActor(obj.edges, model, paired=False)
    truth = np.zeros(m)
    truth[rng.choice(m,60,replace=False)] = 1.
    active = truth > 0
    sigma = .01
    names = ('weighted','hard_01','soft_025','plain_kf')
    estimates = {name: np.ones(m) for name in names[1:]}
    # Riccati update is identical across all three linear Kalman controls.
    I = np.eye(m)
    P = I * .25
    losses = {name: [] for name in names}
    caps = 0
    above_grid = 0
    for t in range(159):
        if t in (40,80,120):
            add = rng.random() < .5
            chosen = rng.choice(np.flatnonzero(~active if add else active))
            active[chosen] = add
            truth[chosen] = rng.normal(1.,.1) if add else 0.
        if t:
            truth[active] += rng.normal(0.,sigma,size=active.sum())
        q = rng.normal(size=20)
        H = B * (B.T @ q)
        y = ((B * truth) @ B.T) @ q + rng.normal(0.,sigma,size=20)
        above_grid += np.count_nonzero(truth>1)
        update = tracker.update(H.T @ H / sigma**2,H.T @ y / sigma**2)
        point = update['support_action']
        caps += int(not update['converged'])
        P += I * sigma**2
        PH = P @ H.T
        K = np.linalg.solve(H @ PH + np.eye(20)*sigma**2, PH.T).T
        P -= K @ PH.T
        P = (P + P.T)*.5
        for name, prev in estimates.items():
            x = np.maximum(0., prev + K @ (y - H @ prev))
            if name=='hard_01':
                x[x < .1] = 0.
            elif name=='soft_025':
                x = np.maximum(0., x - .25)
            estimates[name] = x
        for name, x in dict(weighted=point, **estimates).items():
            losses[name].append([np.mean((x-truth)**2), np.mean((x>.1)!=active)])
    return dict(seed=seed, capped=caps, above_grid=int(above_grid),
                scores={name:dict(mse=np.mean(v,axis=0)[0],eier=np.mean(v,axis=0)[1])
                        for name,v in losses.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('outputs',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str((args.outputs/'theta_u_independent_20261027').resolve()))
    import run as original
    r=original.r
    r.load_numeric()
    config=json.loads((original.V60/'PROTOCOL_V60.json').read_text(encoding='utf-8-sig'))
    model=r.model_load(config)
    with threadpool_limits(limits=1):
        rows=[]
        for seed in range(25112601,25112606):
            rows.append(trial(seed,r,model))
            print(seed,rows[-1]['capped'],flush=True)
    Path(__file__).with_name('dabush_linear_results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    for method in rows[0]['scores']:
        print(method, {k:np.mean([row['scores'][method][k] for row in rows]) for k in ('mse','eier')})
