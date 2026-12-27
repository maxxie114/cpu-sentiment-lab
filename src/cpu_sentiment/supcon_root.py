"""Adaptive supervised-contrastive root continuation with frozen self-anchor controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import rdrop_continuation as core
from . import anchor_ablation as previous
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle as raw_load_bundle
from .scratch_data import key
from .scratch_plus import batches, hashes
from .util import cpu, get_json, put_json

PRIOR=Path('/agent/workspace/recovery/rdrop-run')
PREV_FREEZE=previous.PREV_FREEZE
core.CFG=dict(core.CFG,arms=['supcon'],self_weight=0.30,rdrop_weight=0.0,
              supcon_weight=0.1,supcon_temp=0.3)
_original_input_lock=previous._original_input_lock
_original_objective=core.objective
_original_save=core.save
_views=[]


def supervised_contrastive(first,second,labels,temperature=0.3):
    if first.ndim!=2 or first.shape!=second.shape or labels.ndim!=1 or len(labels)!=len(first) or not len(labels):
        raise ValueError('Invalid supervised contrastive batch')
    if temperature<=0:raise ValueError('Contrastive temperature must be positive')
    representations=F.normalize(torch.cat((first,second),dim=0),p=2,dim=-1)
    truth=torch.cat((labels,labels),dim=0)
    similarity=representations@representations.T/temperature
    self_mask=torch.eye(len(truth),dtype=torch.bool,device=truth.device)
    positives=(truth[:,None]==truth[None,:]) & ~self_mask
    counts=positives.sum(dim=1)
    if not bool((counts>0).all()):raise ValueError('No positive for an anchor')
    logits=similarity.masked_fill(self_mask,-torch.inf)
    logp=logits-torch.logsumexp(logits,dim=1,keepdim=True)
    return -logp.masked_fill(~positives,0.).sum(dim=1).div(counts).mean()


def instrument(model):
    """Capture normalized classifier-input representation; no extra stochastic forward."""
    def observe(module,inputs,output):
        if module.training and torch.is_grad_enabled(): _views.append(output)
    model.classifier[0].register_forward_hook(observe)
    return model


def instrumented_load(path):
    model,tok,meta=raw_load_bundle(path)
    return instrument(model),tok,meta


def contrastive_objective(a,b,labels,anchor,weight):
    if len(_views)!=2:raise RuntimeError(f'Expected exactly two representation views, got {len(_views)}')
    first,second=_views;_views.clear()
    base,consistency=_original_objective(a,b,labels,anchor,weight)
    contrast=supervised_contrastive(first,second,labels,core.CFG['supcon_temp'])
    return base+core.CFG['supcon_weight']*contrast,consistency


def input_lock(a):
    out=a.out.resolve()
    for p in [PRIOR,Path('/agent/workspace/recovery/anchor-run'),Path('/agent/workspace/recovery/teacher-root-run'),a.base,a.data]:
        p=p.resolve()
        if out==p or out in p.parents or p in out.parents:
            raise ValueError('Output overlaps prior artifacts or data')
    old=_original_input_lock(a)
    old['adaptive_supcon_source']=sha256(Path(__file__))
    old['control_evidence']=previous.validate_previous(a)
    old['adaptive_after_prior_dev']=True
    return old


def save_model(path,model,base,metadata):
    metadata['research'].update(stage='adaptive supervised-contrastive root continuation',
                                objective='0.1 supervised contrastive, 2 dropout views, T=0.3',
                                teacher='frozen seed-201 student; inherits pretrained DistilBERT')
    return _original_save(path,model,base,metadata)

core.input_lock=input_lock
core.load_bundle=instrumented_load
core.objective=contrastive_objective
core.save=save_model


def audit(a):
    core.lock(a)
    roots,internal,dev,train,_,_=core.load_data(a)
    n=len(roots); summary=[]
    for seed in core.CFG['seeds']:
        plan=batches(train,core.CFG['batch'],seed)
        same=[sum(train[i][1] for i in ix) for ix in plan]
        summary.append(dict(seed=seed,updates=len(plan),single_class_batches=sum(x==0 or x==len(ix) for x,ix in zip(same,plan)),
                            min_batch=min(map(len,plan)),max_batch=max(map(len,plan))))
    result=dict(n_roots=n,n_internal=len(internal),n_reused_dev=len(dev),plans=summary,
                roots_sha256=core.data_fingerprint(roots),original_test_opened=False,
                note='Both classes and pair masks come from train-root labels only; dev texts read only for historical exclusion mapping.')
    p=a.out/'batch-audit.json'
    if p.exists() and get_json(p)!=result:raise ValueError('Prior batch audit changed')
    if not p.exists():put_json(p,result)
    print(json.dumps(result,indent=2),flush=True)


def dev(a):
    core.lock(a); f=a.out/'freeze.json'; fr=get_json(f)
    for r in fr['arms']:
        if hashes(a.out/'arms'/f"{r['arm']}-{r['seed']}"/'bundle')!=r['bundle_sha256']:raise ValueError('Frozen bundle changed')
    marker=a.out/'dev-opened.json'; m=dict(freeze_sha256=sha256(f),control_freeze_sha256=PREV_FREEZE,
                                          split='original repeatedly reused SST development, not fresh',adaptive=True)
    if marker.exists():
        if get_json(marker)!=m:raise ValueError('Dev marker mismatch')
    else:put_json(marker,m)
    _,_,rows,_,_,_=core.load_data(a);_,tok,_=raw_load_bundle(a.base)
    data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows])); gold=np.array([r.label for r in rows])
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))}
    gid=np.array([groups[key(r.text)] for r in rows]); ng=len(groups); results={};comparisons=[]
    rng=np.random.default_rng(20261230)
    for seed in core.CFG['seeds']:
        name=f'supcon-{seed}';bundle=a.out/'arms'/name/'bundle';p=a.out/'dev'/f'{name}.json';p.parent.mkdir(exist_ok=True)
        if p.exists():r=get_json(p)
        else:
            model,_,_=raw_load_bundle(bundle);logits=core.predict(model,data,core.CFG['batch']);pred=logits.argmax(-1).tolist()
            r=dict(name=name,predictions=pred,accuracy=float(np.mean(np.array(pred)==gold)),correct=int(sum(np.array(pred)==gold)),n=len(gold),
                   cross_entropy=float(F.cross_entropy(logits,torch.tensor(gold)).item()),model_sha256=sha256(bundle/'model.safetensors'))
            put_json(p,r)
        if len(r['predictions'])!=len(gold) or r['model_sha256']!=sha256(bundle/'model.safetensors'):raise ValueError('Prediction identity mismatch')
        prior=get_json(PRIOR/'dev'/f'two-pass-control-{seed}.json')
        x=(np.array(r['predictions'])==gold).astype(float)-(np.array(prior['predictions'])==gold).astype(float)
        sums=np.bincount(gid,weights=x,minlength=ng);counts=np.bincount(gid,minlength=ng);bs=[]
        for _ in range(10000):
            ix=rng.integers(0,ng,size=ng);bs.append(sums[ix].sum()/counts[ix].sum())
        comparisons.append(dict(seed=seed,supcon_minus_control=float(x.mean()),paired_group_bootstrap_95=np.quantile(bs,[.025,.975]).tolist(),
                                corrected=int((x>0).sum()),newly_wrong=int((x<0).sum())))
        results[name]={k:v for k,v in r.items() if k!='predictions'}
        results[f'two-pass-control-{seed}']={k:v for k,v in prior.items() if k!='predictions'}
    out=dict(adaptive=True,freeze_sha256=sha256(f),control_freeze_sha256=PREV_FREEZE,
             split=m['split'],results=results,paired=comparisons,original_test_opened=False,
             caveat='Same encoder passes and updates, but extra contrastive matrix FLOPs. Binary labels may collapse sentiment nuances.',
             lineage='Random-initialized Transformer inherits pretrained SST-2 DistilBERT knowledge and pretrained WordPiece')
    put_json(a.out/'report.json',out);print(json.dumps(out,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','fit','freeze','dev'])
    for name in ('data','base','out','prior'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();cpu(1)
    {'audit':audit,'fit':core.run_fit,'freeze':core.freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
