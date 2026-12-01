"""Matched stress test of noise-scale estimation in graph edge tracking."""
import argparse
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'round8/experiments'))
from confirmation import dataset, metrics

REGIMES = ('unchanged', 'isotropic', 'positive_corr', 'negative_corr', 'unequal', 'student5')


def shape_matrix(regime, seed, n):
    if regime in ('positive_corr', 'negative_corr'):
        rho = .6 if regime == 'positive_corr' else -.15
        return (1-rho)*np.eye(n) + rho*np.ones((n,n))
    if regime == 'unequal':
        variances = np.ones(n)
        variances[seed % n] = 5
        return np.diag(variances/variances.mean())
    return np.eye(n)


def simulate(base, truth, B, regime, seed):
    old = base['states']
    new = old.copy()
    n = len(B)
    scale = .03 if regime == 'unchanged' else .09
    covariance = scale**2*shape_matrix(regime,seed,n)
    factor = np.linalg.cholesky(covariance)
    rng = np.random.default_rng(seed + 100000)
    for t in range(12,24):
        drift = base['a']*np.eye(n) - base['eta']*((B*truth[t])@B.T)
        noise = (old[t,1:]-old[t,:-1]@drift.T-base['inputs'][t])/.03
        errors = noise@factor.T
        if regime == 'student5':
            errors *= np.sqrt(3/rng.chisquare(5,size=errors.shape))
        new[t,0] = new[t-1,-1]
        for k in range(24):
            new[t,k+1] = drift@new[t,k]+base['inputs'][t,k]+errors[k]
    if regime=='unchanged':
        np.testing.assert_allclose(new,old,atol=1e-12,rtol=0)
    return dict(base,states=new),covariance


def evaluate(r,obj,B,model,obs,truth,edge,outage,covariance):
    modes=('nominal','common')
    trackers={mode:r.OldActor(obj.edges,model,paired=False) for mode in (*modes,'known_cov')}
    filters={mode:r.Author(obj.m,kind='hard',tau=.1,box=True) for mode in modes}
    plan=r.fast.IncidenceStatisticsPlan(obj)
    points={key:[] for key in [*trackers,'kf_nominal','kf_common']}
    capped=dict.fromkeys(trackers,0)
    variances=[]
    for t in range(24):
        X=obs['states'][t,:-1]
        y=obs['a']*X+obs['inputs'][t]-obs['states'][t,1:]
        z=y.sum(axis=1)/np.sqrt(len(B))
        if t>=12: variances.append(np.mean(z*z))
        for mode in modes:
            sigma=.03 if mode=='nominal' else float(np.sqrt(np.mean(z*z)))
            stat,_,_=r.statistics_for(obj,plan,dict(obs,sigma=sigma),t)
            out=trackers[mode].update(stat.G,stat.h)
            capped[mode]+=int(not out['converged'])
            points[mode].append(out['support_action'])
            point,meta=filters[mode].update(stat,dense_loader=r.dense_loader(obj,B,X,y,obs['eta'],sigma))
            assert meta['success']
            points['kf_'+mode].append(point.copy())
        noise_cov=covariance if t>=12 else .03**2*np.eye(len(B))
        # Left-whiten each node observation vector and its edge design.
        W=solve_triangular(np.linalg.cholesky(noise_cov),np.eye(len(B)),lower=True)
        H=np.concatenate([(W@B)*(obs['eta']*(B.T@x)) for x in X])
        obs_white=(y@W.T).ravel()
        out=trackers['known_cov'].update(H.T@H,H.T@obs_white)
        capped['known_cov']+=int(not out['converged'])
        points['known_cov'].append(out['support_action'])
    common_var=covariance.sum()/len(B)
    contrast_var=(np.trace(covariance)-common_var)/(len(B)-1)
    return {key:dict(**metrics(np.asarray(p),truth,edge,outage),capped=capped.get(key),
                     scale_ratio=np.mean(variances)/contrast_var,expected_ratio=common_var/contrast_var)
            for key,p in points.items()}


def main(code_root):
    sys.path.insert(0,str(code_root/'theta_u_independent_20261027'))
    import run as original
    r=original.r
    r.load_numeric()
    model=r.model_load(json.loads((original.V60/'PROTOCOL_V60.json').read_text(encoding='utf-8-sig')))
    obj,B=r.structure(6)
    rows=[]
    for seed in range(6120301,6120309):
        for sd,outage in itertools.product((0.,.3),(False,True)):
            base,truth,edge=dataset(obj,B,seed,False,sd,outage,False)
            for regime in REGIMES:
                obs,cov=simulate(base,truth,B,regime,seed)
                data=evaluate(r,obj,B,model,obs,truth,edge,outage,cov)
                for method,record in data.items():
                    rows.append(dict(seed=seed,input_sd=sd,outage=outage,regime=regime,method=method,**record))
        print('completed',seed,flush=True)
    assert len(rows)==8*4*6*5
    (HERE/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('code_root',type=Path)
    with threadpool_limits(limits=1):
        main(parser.parse_args().code_root.resolve())
