"""Post-hoc training-triple relation diagnostic; not held-out evaluation."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from . import composition_triples as study
from .data import sha256
from .model import load_bundle
from .scratch_plus import hashes,tensor_batch
from .util import cpu,get_json,put_json


@torch.inference_mode()
def score(model,parents,left,right,cfg):
    model.eval();nall=len(parents);out={k:dict(loss=0.,satisfied=0,n=0) for k in ('true','swapped')}
    for start in range(0,nall,cfg['triples_per_batch']):
        ix=list(range(start,min(start+cfg['triples_per_batch'],nall)));n=len(ix)
        if n%2:raise ValueError('Expected intact matched blocks')
        items=[parents[k] for k in ix]+[left[k] for k in ix]+[right[k] for k in ix]
        x,mask,y=tensor_batch(items,list(range(len(items))));z=model(x,mask);g=torch.stack((y[:n],y[n:2*n],y[2*n:]),1)
        signs=(2*g[:,0]-g[:,1]-g[:,2]).sign();m=z[:,1]-z[:,0]
        for arm in ('true','swapped'):
            order=torch.arange(n)
            if arm=='swapped':order=order^1
            relative=m[:n]-.5*(m[n:2*n][order]+m[2*n:3*n][order]);signed=signs*relative
            out[arm]['loss']+=float(F.softplus(cfg['relation_margin']-signed).sum())
            out[arm]['satisfied']+=int((signed>0).sum());out[arm]['n']+=n
    return {k:dict(n=v['n'],mean_softplus=v['loss']/v['n'],sign_satisfied=v['satisfied'],
                   fraction_sign_satisfied=v['satisfied']/v['n']) for k,v in out.items()}


def main():
    p=argparse.ArgumentParser()
    for n in ('data','base','tree-a','tree-b','out','prior','control','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    if sha256(a.out/'freeze.json')!='c97c030c981bd1ac7c8041d3a466252a8dc9c381678b0236f046806b99604523':raise ValueError('Composition freeze mismatch')
    cfg,blocks,roots,internal,dev,parents,left,right,rootdata,valid=study.setup(a);locked=study.lock(a,cfg,blocks,roots,internal);f=get_json(a.out/'freeze.json')
    if f['lock_sha256']!=sha256(a.out/'lock.json'):raise ValueError('Frozen study lock changed')
    paths={'fixed-seed201':a.base}
    for r in f['arms']:
        name=f"{r['arm']}-{r['seed']}";d=a.out/'arms'/name;steps=study.plan(r['seed'],len(blocks),len(roots),cfg)
        current=study.hardened.validate_done(d,r['arm'],r['seed'],f['lock_sha256'],locked['batch_plan_sha256'][str(r['seed'])],len(steps))
        if current!=r or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Frozen arm changed')
        paths[name]=d/'bundle'
    result={}
    for name,path in paths.items():
        model,_,_=load_bundle(path);result[name]=dict(model_sha256=sha256(path/'model.safetensors'),relations=score(model,parents,left,right,cfg))
    out=dict(split='same 1024 training triples used by both arms',adaptive_after_dev=True,results=result,original_test_opened=False,
             caveat='Training-set relation fit only; neither binary accuracy nor held-out evidence. Results cannot establish causal compositional generalization.')
    put_json(a.out/'train_relation_probe.json',out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
