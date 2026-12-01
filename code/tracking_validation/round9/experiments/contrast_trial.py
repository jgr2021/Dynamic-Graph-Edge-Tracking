"""Fit nuisance scale to contrast residuals and test on independent graph draws."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from noise_stress import simulate, dataset, metrics, REGIMES, HERE
from scipy.linalg import solve_triangular


def test(r,obj,B,model,obs,truth,edge,outage,cov,kf_plan):
    modes=('nominal','common','contrast')
    graph={key:r.OldActor(obj.edges,model,paired=False) for key in (*modes,'known_cov')}
    kf={key:r.Author(obj.m,kind='hard',tau=.1,box=True) for key in modes}
    points={key:[] for key in [*graph, *('kf_'+key for key in modes)]}
    caps=dict.fromkeys(graph,0)
    scale={key:[] for key in modes}
    n=len(B)
    target=(np.trace(cov)-cov.sum()/n)/(n-1)
    for t in range(24):
        X=obs['states'][t,:-1]
        y=obs['a']*X+obs['inputs'][t]-obs['states'][t,1:]
        H=np.concatenate([B*(obs['eta']*(B.T@x)) for x in X])
        centered=(y-y.mean(axis=1,keepdims=True)).ravel()
        coef,_,rank,_=np.linalg.lstsq(H,centered,rcond=None)
        err=centered-H@coef
        variance={'nominal':.03**2,'common':np.mean((y.sum(axis=1)/np.sqrt(n))**2),
                  'contrast':(err@err)/(len(y)*(n-1)-rank)}
        for key,var in variance.items():
            assert var>0
            sigma=np.sqrt(var)
            gram=H.T@H/var
            natural=H.T@y.ravel()/var
            out=graph[key].update(gram,natural)
            points[key].append(out['support_action'])
            caps[key]+=int(not out['converged'])
            # Use the same public Kalman implementation and input convention.
            stat,_,_=r.statistics_for(obj,kf_plan,dict(obs,sigma=sigma),t)
            est,meta=kf[key].update(stat,dense_loader=r.dense_loader(obj,B,X,y,obs['eta'],sigma))
            assert meta['success']
            points['kf_'+key].append(est.copy())
            if t>=12:scale[key].append(var/target)
        W=solve_triangular(np.linalg.cholesky(cov if t>=12 else .03**2*np.eye(n)),np.eye(n),lower=True)
        white_H=np.concatenate([(W@B)*(obs['eta']*(B.T@x)) for x in X])
        white_y=(y@W.T).ravel()
        out=graph['known_cov'].update(white_H.T@white_H,white_H.T@white_y)
        points['known_cov'].append(out['support_action'])
        caps['known_cov']+=int(not out['converged'])
    return {key:dict(**metrics(np.asarray(p),truth,edge,outage),capped=caps.get(key),ratio=(
            np.mean(scale[key.replace('kf_','')]) if key!='known_cov' else None)) for key,p in points.items()}


def main(code_root):
    sys.path.insert(0,str(code_root/'theta_u_independent_20261027'))
    import run as original
    r=original.r
    r.load_numeric()
    model=r.model_load(json.loads((original.V60/'PROTOCOL_V60.json').read_text(encoding='utf-8-sig')))
    obj,B=r.structure(6)
    plan=r.fast.IncidenceStatisticsPlan(obj)
    rows=[]
    for seed in range(6120401,6120409):
        for sd,outage in itertools.product((0.,.3),(False,True)):
            base,truth,edge=dataset(obj,B,seed,False,sd,outage,False)
            for regime in REGIMES:
                obs,cov=simulate(base,truth,B,regime,seed)
                data=test(r,obj,B,model,obs,truth,edge,outage,cov,plan)
                for method,record in data.items():
                    rows.append(dict(seed=seed,input_sd=sd,outage=outage,regime=regime,method=method,**record))
        print(seed,flush=True)
    assert len(rows)==8*4*6*7
    (HERE/'contrast_results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('code_root',type=Path)
    with threadpool_limits(limits=1): main(parser.parse_args().code_root.resolve())
