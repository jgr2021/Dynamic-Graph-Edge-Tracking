"""Execute the fixed 2026-12-01 protocol. Reference methods come from round 6."""
import argparse
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'round6/experiments'))
from matched import BinaryTracker


def dataset(obj,B,seed,binary,excitation,outage,noise_jump):
    rng=np.random.default_rng(seed)
    path=rng.permutation(6)
    edges=list(map(tuple,obj.edges))
    active=[edges.index(tuple(sorted(pair))) for pair in zip(path[:-1],path[1:])]
    monitored=active[1]
    active.extend(rng.choice(sorted(set(range(15))-set(active)),2,replace=False))
    strengths=rng.uniform(.25,.9,len(active))
    initial=np.zeros(15)
    initial[active]=1. if binary else strengths
    truth=np.tile(initial,(24,1))
    if outage: truth[12:,monitored]=0.
    inputs=rng.normal(size=(24,24,6))*excitation
    noises=rng.normal(size=inputs.shape)*.03
    if noise_jump: noises[12:]*=3.
    states=np.empty((24,25,6))
    state=rng.normal(size=6)
    eta=.8/6
    for t,w in enumerate(truth):
        states[t,0]=state
        drift=.95*np.eye(6)-eta*((B*w)@B.T)
        for k in range(24):
            state=drift@state+inputs[t,k]+noises[t,k]
            states[t,k+1]=state
    return dict(states=states,inputs=inputs,eta=eta,sigma=.03,a=.95),truth,monitored


def metrics(p,w,edge,outage):
    err=p-w
    active=w>0
    present=p>0
    risk=bool(present[11,edge])
    delay=None
    if outage and risk:
        delay=next((i for i in range(11) if not present[12+i:14+i,edge].any()),12)
    return dict(rmse=float(np.sqrt(np.mean(err**2))),post=float(np.sqrt(np.mean(err[12:]**2))),
                f1=float(2*(active&present).sum()/(active.sum()+present.sum())),risk=risk,
                false_alarm=(bool((~present[12:18,edge]).any()) if risk and not outage else None),
                delay=delay,event_rmse=float(np.sqrt(np.mean((err[12]-err[11])**2))) if outage else None)


def main(outputs, seeds=range(6120101,6120109), estimate_noise=False, result_name='confirmation_results.json'):
    sys.path.insert(0,str(outputs/'theta_u_independent_20261027'))
    import run as original
    r=original.r
    r.load_numeric()
    config=json.loads((original.V60/'PROTOCOL_V60.json').read_text(encoding='utf-8-sig'))
    r.setup(config)
    model=r.model_load(config)
    obj,B=r.structure(6)
    plan=r.fast.IncidenceStatisticsPlan(obj)
    results=[]
    for seed in seeds:
        for binary,sd,outage,jump in itertools.product((False,True),(0.,.3),(False,True),(False,True)):
            obs,w,edge=dataset(obj,B,seed,binary,sd,outage,jump)
            tracker=r.OldActor(obj.edges,model,paired=False)
            bet=BinaryTracker(B)
            baselines={name:r.Author(obj.m,kind=kind,tau=tau,box=True) for name,kind,tau in
                       [('hard','hard',.1),('soft','soft',.25),('unshrunk','soft',0.)]}
            names=['proposed','cutoff','binary',*baselines]
            p={key:[] for key in names}
            timings=dict.fromkeys(names,0.)
            caps=0
            for t in range(24):
                if estimate_noise:
                    # Incidence columns sum to zero. The normalized common-mode
                    # residual contains only the isotropic process innovation.
                    X = obs['states'][t,:-1]
                    residual = obs['a']*X + obs['inputs'][t] - obs['states'][t,1:]
                    common_mode = residual.sum(axis=1)/np.sqrt(len(B))
                    obs['sigma'] = float(np.sqrt(np.mean(common_mode**2)))
                stat,X,y=r.statistics_for(obj,plan,obs,t)
                tic=perf_counter()
                result=tracker.update(stat.G,stat.h)
                common=perf_counter()-tic
                timings['proposed']+=common
                caps+=int(not result['converged'])
                p['proposed'].append(result['support_action'])
                mu=result['mean_action']
                tic=perf_counter()
                p['cutoff'].append(np.where(mu>.1,mu,0.))
                timings['cutoff']+=common+perf_counter()-tic
                tic=perf_counter()
                p['binary'].append(bet.update(X,y,obs['eta'],obs['sigma']))
                timings['binary']+=perf_counter()-tic
                for name,actor in baselines.items():
                    tic=perf_counter()
                    point,meta=actor.update(stat,dense_loader=r.dense_loader(obj,B,X,y,obs['eta'],obs['sigma']))
                    assert meta['success']
                    timings[name]+=perf_counter()-tic
                    p[name].append(point.copy())
            for key in names:
                results.append(dict(seed=seed,binary_truth=binary,input_sd=sd,outage=outage,noise_jump=jump,
                                    method=key,caps=caps if key in ('proposed','cutoff') else None,
                                    fit_seconds=timings[key],**metrics(np.asarray(p[key]),w,edge,outage)))
        print('finished seed',seed,flush=True)
    assert len(results)==len(seeds)*16*6
    (HERE/result_name).write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('outputs',type=Path)
    with threadpool_limits(limits=1):
        main(parser.parse_args().outputs.resolve())
