"""Reproduce frozen posterior updates and extend only the within-block iteration budget."""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import types

import numpy as np
from numba import njit
from scipy.special import logsumexp, rel_entr, xlogy
from threadpoolctl import threadpool_limits


def exact_check(actor_type, model):
    edges = np.array([[0, 1], [1, 2]])
    values = model['values']
    initial = model['loginitial']
    records = []
    for coupling in (0., .92, -.92):
        G = 60 * np.array([[1., coupling], [coupling, 1.]])
        h = G @ np.array([.3, .6])
        actor = actor_type(edges, model, paired=False)
        out = actor.update(G, h)
        u, v = values[:, None], values[None, :]
        log_joint = (initial[:, None]+initial[None, :] + h[0]*u + h[1]*v
                     - .5*(G[0,0]*u*u + 2*G[0,1]*u*v + G[1,1]*v*v))
        joint = np.exp(log_joint-logsumexp(log_joint))
        exact = np.stack((joint.sum(axis=1),joint.sum(axis=0)))
        q = np.tile(np.exp(initial), (2,1))
        max_identity_error = 0.
        def objective():
            product = q[0,:,None]*q[1,None,:]
            return np.sum(product*log_joint-xlogy(product,product))
        for _ in range(out['sweeps']):
            for e in (0,1):
                old = q[e].copy()
                before = objective()
                score = initial-.5*G[e,e]*values**2+values*(h[e]-G[e,1-e]*(q[1-e]@values))
                q[e] = np.exp(score-logsumexp(score))
                max_identity_error=max(max_identity_error,abs(objective()-before-rel_entr(old,q[e]).sum()))
        np.testing.assert_allclose(q,out['q'],atol=1e-11,rtol=0.)
        error=float(np.max(np.abs(q@values-exact@values)))
        if coupling == 0:
            np.testing.assert_allclose(q,exact,atol=1e-11,rtol=0.)
        assert max_identity_error < 1e-10
        records.append(dict(coupling=coupling, max_mean_error=error, sweeps=out['sweeps'],
                            gain_identity_error=max_identity_error, KL_to_joint=logsumexp(log_joint)-objective()))
    return records


def main(outputs):
    sys.path.insert(0,str(outputs/'theta_u_independent_20261027'))
    import run as original
    r=original.r
    r.load_numeric()
    model=r.model_load(json.loads((original.V60/'PROTOCOL_V60.json').read_text(encoding='utf-8-sig')))
    actor_type=r.OldActor
    kernel=inspect.getmodule(actor_type)._cavi.py_func
    extended=njit(cache=False,fastmath=False)(types.FunctionType(kernel.__code__,dict(kernel.__globals__, MAX_SWEEPS=300)))
    result={'exact':exact_check(actor_type,model)}
    for scenario in ('original','20node'):
        rows=[]
        count=0
        def inspect_block(out):
            nonlocal count
            count+=1
            if out['converged']:
                return
            p=extended(out['flat_logprior'],out['flat_prior_q'],out['groups'],out['offsets'],
                       model['values'],out['G'],out['h'])
            hist=p[7]
            np.testing.assert_allclose(hist[:31],out['elbo_history'],atol=1e-7,rtol=1e-13)
            q=p[1].reshape(-1,65)
            mu=q@model['values']
            readout=np.where(q[:,0]<.5,mu/np.maximum(1-q[:,0],1e-15),0)
            rows.append(dict(case=case,block=out['step'],sweeps=int(p[8]),converged=bool(p[9]),
                             elbo_gain=float(hist[-1]-hist[30]),
                             max_mean_shift=float(np.max(np.abs(mu-out['current_mean']))),
                             max_readout_shift=float(np.max(np.abs(readout-out['support_action'])))))
        if scenario=='original':
            for path in sorted((original.ROOT/'runs').iterdir()):
                if not path.is_dir():continue
                case=path.name
                with np.load(path/'observations.npz') as f:obs=dict(f)
                obj,B=r.structure(obs['states'].shape[-1])
                plan=r.fast.IncidenceStatisticsPlan(obj)
                actor=actor_type(obj.edges,model,paired=False)
                with np.load(path/'inference.npz') as f:archived=f['old_support__theta']
                for t,expected in enumerate(archived):
                    stat,_,_=r.statistics_for(obj,plan,obs,t)
                    out=actor.update(stat.G,stat.h)
                    np.testing.assert_allclose(out['support_action'],expected,rtol=0,atol=1e-9)
                    inspect_block(out)
        else:
            # Reuse the original pilot simulator. The extended update never feeds the next prior.
            pilot=Path(__file__).resolve().parents[2]/'round6/experiments/dabush_linear.py'
            spec=importlib.util.spec_from_file_location('pilot',pilot)
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            class Observer(actor_type):
                def update(self,G,h):
                    out=super().update(G,h)
                    inspect_block(out)
                    return out
            wrapper=types.SimpleNamespace(structure=r.structure,OldActor=Observer)
            for stored in json.loads(pilot.with_name('dabush_linear_results.json').read_text()):
                case=str(stored['seed'])
                replay=module.trial(stored['seed'],wrapper,model)
                assert replay['capped']==stored['capped']
                np.testing.assert_allclose(replay['scores']['weighted']['mse'],stored['scores']['weighted']['mse'])
        assert (count,len(rows))==((1728,14) if scenario=='original' else (795,795))
        result[scenario]=dict(blocks=count,capped=len(rows),diagnostics=rows)
        dest=Path(__file__).with_name('convergence_results.json')
        dest.write_text(json.dumps(result,indent=2,allow_nan=False))
        print(scenario,count,len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('outputs',type=Path)
    with threadpool_limits(limits=1):
        main(parser.parse_args().outputs.resolve())
