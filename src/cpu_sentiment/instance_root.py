"""Adaptive instance-discrimination root continuation with frozen controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import supcon_root as sup
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .scratch_data import key
from .scratch_plus import batches,hashes
from .util import cpu,get_json,put_json

core=sup.core
core.CFG=dict(core.CFG,arms=['instance'],contrastive_mode='instance-positive-two-dropout-views')
SUPCON=Path('/agent/workspace/recovery/supcon-run')
SUPCON_FREEZE='faf07fdeec1eab64d94bdd0b3d8c0dd015af5e2dff94bae91a89a56424166fe6'
_original_input_lock=sup.input_lock


def instance_contrastive(first,second,labels,temperature=0.3):
    if first.ndim!=2 or first.shape!=second.shape or labels.ndim!=1 or len(labels)!=len(first) or not len(labels):
        raise ValueError('Invalid instance contrastive batch')
    if temperature<=0:raise ValueError('Contrastive temperature must be positive')
    n=len(labels);z=F.normalize(torch.cat((first,second),dim=0),p=2,dim=-1)
    logits=z@z.T/temperature
    logits=logits.masked_fill(torch.eye(2*n,dtype=torch.bool,device=z.device),-torch.inf)
    target=(torch.arange(2*n,device=z.device)+n)%(2*n)
    return F.cross_entropy(logits,target)


def input_lock(a):
    out=a.out.resolve();s=SUPCON.resolve()
    if out==s or out in s.parents or s in out.parents:raise ValueError('Output overlaps previous SupCon artifacts')
    old=_original_input_lock(a)
    if sha256(SUPCON/'freeze.json')!=SUPCON_FREEZE:raise ValueError('SupCon freeze changed')
    f=get_json(SUPCON/'freeze.json');records={}
    for seed in core.CFG['seeds']:
        r=next(x for x in f['arms'] if x['arm']=='supcon' and x['seed']==seed)
        path=SUPCON/'arms'/f'supcon-{seed}'/'bundle'
        if hashes(path)!=r['bundle_sha256']:raise ValueError('SupCon bundle changed')
        pred=SUPCON/'dev'/f'supcon-{seed}.json'
        if get_json(pred)['model_sha256']!=r['bundle_sha256']['model.safetensors']:raise ValueError('SupCon prediction mismatch')
        records[str(seed)]=dict(bundle=r['bundle_sha256'],prediction_sha256=sha256(pred))
    old['adaptive_instance_source']=sha256(Path(__file__))
    old['comparison_supcon']=dict(freeze_sha256=SUPCON_FREEZE,records=records)
    old['adaptive_after_prior_dev']=True
    return old


def save_model(path,model,base,metadata):
    metadata['research'].update(stage='adaptive instance-contrastive root continuation',
       objective='0.1 instance contrastive on two dropout views, T=0.3',
       teacher='frozen seed-201 student; inherits pretrained DistilBERT')
    return sup._original_save(path,model,base,metadata)

sup.supervised_contrastive=instance_contrastive
core.input_lock=input_lock
core.save=save_model


def audit(a):
    core.lock(a)
    roots,internal,dev,train,_,_=core.load_data(a);plans=[]
    for seed in core.CFG['seeds']:
        plan=batches(train,core.CFG['batch'],seed)
        positives=[sum(train[i][1] for i in ix) for ix in plan]
        plans.append(dict(seed=seed,updates=len(plan),single_class_batches=sum(x==0 or x==len(ix) for x,ix in zip(positives,plan)),
                          min_batch=min(map(len,plan)),max_batch=max(map(len,plan))))
    result=dict(n_roots=len(roots),n_internal=len(internal),n_reused_dev=len(dev),plans=plans,
                roots_sha256=core.data_fingerprint(roots),original_test_opened=False,
                note='Gold train labels supervise CE only; instance contrastive positives are paired dropout views, not labels. Dev texts read only for historical exclusion mapping.')
    path=a.out/'batch-audit.json'
    if path.exists() and get_json(path)!=result:raise ValueError('Prior batch audit changed')
    if not path.exists():put_json(path,result)
    print(json.dumps(result,indent=2),flush=True)


def dev(a):
    core.lock(a);f=a.out/'freeze.json';fr=get_json(f)
    for r in fr['arms']:
        if hashes(a.out/'arms'/f"{r['arm']}-{r['seed']}"/'bundle')!=r['bundle_sha256']:raise ValueError('Frozen bundle changed')
    marker=a.out/'dev-opened.json';m=dict(freeze_sha256=sha256(f),control_freeze_sha256=sup.PREV_FREEZE,
         supcon_freeze_sha256=SUPCON_FREEZE,split='original repeatedly reused SST development, not fresh',adaptive=True)
    if marker.exists():
        if get_json(marker)!=m:raise ValueError('Dev marker mismatch')
    else:put_json(marker,m)
    _,_,rows,_,_,_=core.load_data(a);_,tok,_=load_bundle(a.base)
    data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows])
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))}
    gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups);results={};comparisons=[]
    rng=np.random.default_rng(20261231)
    for seed in core.CFG['seeds']:
        name=f'instance-{seed}';bundle=a.out/'arms'/name/'bundle';p=a.out/'dev'/f'{name}.json';p.parent.mkdir(exist_ok=True)
        if p.exists():r=get_json(p)
        else:
            model,_,_=load_bundle(bundle);logits=core.predict(model,data,core.CFG['batch']);pred=logits.argmax(-1).tolist()
            r=dict(name=name,predictions=pred,accuracy=float(np.mean(np.array(pred)==gold)),correct=int(sum(np.array(pred)==gold)),n=len(gold),
                   cross_entropy=float(F.cross_entropy(logits,torch.tensor(gold)).item()),model_sha256=sha256(bundle/'model.safetensors'))
            put_json(p,r)
        if len(r['predictions'])!=len(gold) or r['model_sha256']!=sha256(bundle/'model.safetensors'):raise ValueError('Prediction identity mismatch')
        base=get_json(sup.PRIOR/'dev'/f'two-pass-control-{seed}.json');scon=get_json(SUPCON/'dev'/f'supcon-{seed}.json')
        results[name]={k:v for k,v in r.items() if k!='predictions'}
        for prior,ref in [(base,'two-pass-control'),(scon,'supcon')]:
            x=(np.array(r['predictions'])==gold).astype(float)-(np.array(prior['predictions'])==gold).astype(float)
            sums=np.bincount(gid,weights=x,minlength=ng);counts=np.bincount(gid,minlength=ng);bs=[]
            for _ in range(10000):
                ix=rng.integers(0,ng,size=ng);bs.append(sums[ix].sum()/counts[ix].sum())
            comparisons.append(dict(seed=seed,reference=ref,instance_minus_reference=float(x.mean()),
                                    paired_group_bootstrap_95=np.quantile(bs,[.025,.975]).tolist(),
                                    corrected=int((x>0).sum()),newly_wrong=int((x<0).sum())))
            results[f'{ref}-{seed}']={k:v for k,v in prior.items() if k!='predictions'}
    out=dict(adaptive=True,freeze_sha256=sha256(f),control_freeze_sha256=sup.PREV_FREEZE,supcon_freeze_sha256=SUPCON_FREEZE,
             split=m['split'],results=results,paired=comparisons,original_test_opened=False,
             caveat='Extra contrastive matrix FLOPs; same-label different examples are negatives and may be false negatives.',
             lineage='Random-initialized Transformer inherits pretrained SST-2 DistilBERT knowledge and pretrained WordPiece')
    put_json(a.out/'report.json',out);print(json.dumps(out,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','fit','freeze','dev'])
    for name in ('data','base','out','prior'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();cpu(1)
    {'audit':audit,'fit':core.run_fit,'freeze':core.freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
