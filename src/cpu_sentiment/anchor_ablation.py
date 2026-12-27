"""Adaptive paired gold-only ablation against frozen completed self-anchor controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import rdrop_continuation as core
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .scratch_data import key
from .scratch_plus import hashes
from .util import cpu, get_json, put_json

PREV_FREEZE='703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f'
PRIOR=Path('/agent/workspace/recovery/rdrop-run')
core.CFG=dict(core.CFG,arms=['gold-only'],self_weight=0.0,rdrop_weight=0.0)
_original_input_lock=core.input_lock


def validate_previous(a):
    previous=get_json(PRIOR/'lock.json'); current=_original_input_lock(a)
    for k in ('base','dataset','prior_config','source'):
        if previous[k]!=current[k]: raise ValueError('Prior control mismatch: '+k)
    for k in ('seeds','batch','lr','weight_decay','smoothing','temperature','teacher_margin_cap','epochs'):
        if previous['protocol'][k]!=core.CFG[k]: raise ValueError('Control protocol mismatch: '+k)
    if previous['protocol']['self_weight']!=0.30 or previous['protocol']['rdrop_weight']!=0.5:
        raise ValueError('Unexpected prior self-anchor control protocol')
    if sha256(PRIOR/'freeze.json')!=PREV_FREEZE: raise ValueError('Prior frozen controls changed')
    fr=get_json(PRIOR/'freeze.json'); control={}
    for seed in core.CFG['seeds']:
        r=next(x for x in fr['arms'] if x['arm']=='two-pass-control' and x['seed']==seed)
        path=PRIOR/'arms'/f'two-pass-control-{seed}'/'bundle'
        if hashes(path)!=r['bundle_sha256']: raise ValueError('Prior control bundle changed')
        p=PRIOR/'dev'/f'two-pass-control-{seed}.json'; pred=get_json(p)
        if pred['model_sha256']!=r['bundle_sha256']['model.safetensors']: raise ValueError('Prior prediction identity mismatch')
        control[str(seed)]=dict(bundle=r['bundle_sha256'],prediction_sha256=sha256(p))
    return dict(prior_freeze_sha256=PREV_FREEZE,controls=control)


def input_lock(a):
    old=_original_input_lock(a)
    old['adaptive_ablation_source']=sha256(Path(__file__))
    old['control_evidence']=validate_previous(a)
    old['adaptive_after_prior_dev']=True
    return old

core.input_lock=input_lock


def dev(a):
    core.lock(a);f=a.out/'freeze.json';fr=get_json(f)
    for r in fr['arms']:
        if hashes(a.out/'arms'/f"{r['arm']}-{r['seed']}"/'bundle')!=r['bundle_sha256']:raise ValueError('Frozen bundle changed')
    marker=a.out/'dev-opened.json';m=dict(freeze_sha256=sha256(f),control_freeze_sha256=PREV_FREEZE,
                                         split='original repeatedly reused SST development, not fresh',adaptive=True)
    if marker.exists():
        if get_json(marker)!=m:raise ValueError('Dev marker mismatch')
    else:put_json(marker,m)
    _,_,rows,_,_,_=core.load_data(a);_,tok,_=load_bundle(a.base)
    data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows])
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))}
    gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups);results={};comparisons=[]
    rng=np.random.default_rng(20261228)
    for seed in core.CFG['seeds']:
        name=f'gold-only-{seed}';bundle=a.out/'arms'/name/'bundle';p=a.out/'dev'/f'{name}.json';p.parent.mkdir(exist_ok=True)
        if p.exists():r=get_json(p)
        else:
            model,_,_=load_bundle(bundle);logits=core.predict(model,data,core.CFG['batch']);pred=logits.argmax(-1).tolist()
            r=dict(name=name,predictions=pred,accuracy=float(np.mean(np.array(pred)==gold)),correct=int(sum(np.array(pred)==gold)),n=len(gold),
                   cross_entropy=float(F.cross_entropy(logits,torch.tensor(gold)).item()),model_sha256=sha256(bundle/'model.safetensors'))
            put_json(p,r)
        if len(r['predictions'])!=len(gold) or r['model_sha256']!=sha256(bundle/'model.safetensors'):raise ValueError('Prediction identity mismatch')
        prior=get_json(PRIOR/'dev'/f'two-pass-control-{seed}.json')
        x=(np.array(r['predictions'])==gold).astype(float)-(np.array(prior['predictions'])==gold).astype(float)
        sums=np.bincount(gid,weights=x,minlength=ng);counts=np.bincount(gid,minlength=ng);bs=[]
        for _ in range(10000):
            ix=rng.integers(0,ng,size=ng);bs.append(sums[ix].sum()/counts[ix].sum())
        comparisons.append(dict(seed=seed,gold_only_minus_self_anchor=float(x.mean()),paired_group_bootstrap_95=np.quantile(bs,[.025,.975]).tolist()))
        results[name]={k:v for k,v in r.items() if k!='predictions'}
        results[f'two-pass-control-{seed}']={k:v for k,v in prior.items() if k!='predictions'}
    out=dict(adaptive=True,freeze_sha256=sha256(f),control_freeze_sha256=PREV_FREEZE,
             split=m['split'],results=results,paired=comparisons,original_test_opened=False,
             caveat='Loss mixture, including gradient scale, differs. No promotion or fresh holdout claim.')
    put_json(a.out/'report.json',out);print(json.dumps(out,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','freeze','dev'])
    for name in ('data','base','out','prior'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();cpu(1)
    {'fit':core.run_fit,'freeze':core.freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
