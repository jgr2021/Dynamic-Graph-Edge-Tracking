"""Isolate single-sample information and fixed-grid range on the five pilot draws."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits

def run(outputs):
    sys.path.insert(0,str(outputs/'theta_u_independent_20261027'))
    import run as original
    r=original.r
    r.load_numeric()
    model=r.model_load(json.loads((original.V60/'PROTOCOL_V60.json').read_text(encoding='utf-8-sig')))
    obj,B=r.structure(20)
    rows=[]
    pilot=Path(__file__).resolve().parents[2]/'round6/experiments/dabush_linear_results.json'
    for ref in json.loads(pilot.read_text()):
        seed=ref['seed']
        rng=np.random.default_rng(seed)
        extra=np.random.default_rng(seed+10000000)
        truth=np.zeros(obj.m)
        truth[rng.choice(obj.m,60,replace=False)]=1.
        active=truth>0
        actors={(n,scale):r.OldActor(obj.edges,model,paired=False) for n in (1,24) for scale in (1,2)}
        metrics={key:[] for key in actors}
        for t in range(159):
            if t in (40,80,120):
                add=rng.random()<.5
                i=rng.choice(np.flatnonzero(~active if add else active))
                active[i]=add
                truth[i]=rng.normal(1.,.1) if add else 0.
            if t:truth[active]+=rng.normal(0.,.01,active.sum())
            q=rng.normal(size=20)
            noise=rng.normal(0.,.01,size=20)
            q_all=np.vstack([q,extra.normal(size=(23,20))])
            obs=q_all@((B*truth)@B.T).T+np.vstack([noise,extra.normal(0.,.01,(23,20))])
            H=np.concatenate([B*(B.T@z) for z in q_all])
            single_H=B*(B.T@q)
            single_y=((B*truth)@B.T)@q+noise
            obs[0]=single_y
            for (n,scale),actor in actors.items():
                A=(single_H if n==1 else H)*scale
                out=actor.update(A.T@A/.01**2,A.T@obs[:n].ravel()/.01**2)
                metrics[n,scale].append((np.mean((scale*out['support_action']-truth)**2),int(not out['converged'])))
        for (n,scale),data in metrics.items():
            mse=np.mean([x[0] for x in data])
            if (n,scale)==(1,1):np.testing.assert_allclose(mse,ref['scores']['weighted']['mse'])
            rows.append(dict(seed=seed,probes=n,grid_max=scale,mse=mse,capped=sum(x[1] for x in data)))
    Path(__file__).with_name('pilot_factors.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('outputs',type=Path)
    with threadpool_limits(limits=1):run(parser.parse_args().outputs.resolve())
