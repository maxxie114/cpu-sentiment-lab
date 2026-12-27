"""Adaptive teacher-root targets versus immutable frozen-student controls; no test data."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from . import rdrop_continuation as core
from . import anchor_ablation as previous
from .data import sha256
from .kd_cache import ASSETS, REVISION, load_teacher, predict, teacher_tokens, verify_assets
from .model import load_bundle
from .scratch_data import key
from .scratch_plus import hashes
from .util import cpu, get_json, put_json

PRIOR=Path('/agent/workspace/recovery/rdrop-run')
TEACHER=Path('/agent/workspace/recovery/teacher')
PREV_FREEZE=previous.PREV_FREEZE
core.CFG=dict(core.CFG,arms=['teacher-root'],self_weight=0.30,rdrop_weight=0.0)
_original_input_lock=previous._original_input_lock


def input_lock(a):
    old=_original_input_lock(a)
    old['adaptive_teacher_source']=sha256(Path(__file__))
    old['control_evidence']=previous.validate_previous(a)
    verify_assets(TEACHER)
    info=get_json(a.out/'anchor.json')
    if info['source']!=ASSETS['model.safetensors'] or info['teacher_revision']!=REVISION:
        raise ValueError('Wrong teacher cache source')
    if sha256(a.out/'anchor.safetensors')!=info['sha256']:raise ValueError('Teacher logits changed')
    old['teacher']=dict(revision=REVISION,assets=ASSETS,cache=info,adaptive_after_prior_dev=True)
    return old

core.input_lock=input_lock
_original_save=core.save

def teacher_save(path,model,base,metadata):
    metadata['research']['teacher']='pretrained SST-2 DistilBERT root logits; teacher revision '+REVISION
    return _original_save(path,model,base,metadata)

core.save=teacher_save


def prepare(a):
    # The cached model inputs are exclusively train roots. Dev texts only exclude overlaps.
    _original_input_lock(a);verify_assets(TEACHER);previous.validate_previous(a)
    a.out.mkdir(parents=True,exist_ok=True)
    p=a.out/'anchor.safetensors';info=a.out/'anchor.json'
    if p.exists() or info.exists(): raise ValueError('Cache exists; inspect rather than recompute')
    if (a.out/'lock.json').exists():raise ValueError('Study already started')
    roots,_,_,train,_,_=core.load_data(a)
    model,tok=load_teacher(TEACHER); seq=teacher_tokens(tok,roots,64)
    if seq!=[tokens for tokens,_ in train]:raise ValueError('Teacher/student tokenization mismatch')
    y=predict(model,tok,seq,24)
    if tuple(y.shape)!=(len(roots),2) or not torch.isfinite(y).all():raise ValueError('Teacher logits invalid')
    temp=p.with_suffix('.tmp');save_file({'logits':y.contiguous()},str(temp));os.replace(temp,p)
    put_json(info,dict(sha256=sha256(p),rows_sha256=core.data_fingerprint(roots),source=ASSETS['model.safetensors'],
                       teacher_revision=REVISION,shape=list(y.shape),split='train roots only',tokenization='exactly matched seed-201'))
    print('Prepared verified train-root teacher logits',len(roots),'sha256',sha256(p),flush=True)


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
    rng=np.random.default_rng(20261229)
    for seed in core.CFG['seeds']:
        name=f'teacher-root-{seed}';bundle=a.out/'arms'/name/'bundle';p=a.out/'dev'/f'{name}.json';p.parent.mkdir(exist_ok=True)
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
        comparisons.append(dict(seed=seed,teacher_minus_self_anchor=float(x.mean()),paired_group_bootstrap_95=np.quantile(bs,[.025,.975]).tolist()))
        results[name]={k:v for k,v in r.items() if k!='predictions'}
        results[f'two-pass-control-{seed}']={k:v for k,v in prior.items() if k!='predictions'}
    out=dict(adaptive=True,freeze_sha256=sha256(f),control_freeze_sha256=PREV_FREEZE,
             split=m['split'],results=results,paired=comparisons,original_test_opened=False,
             caveat='Targets may differ in both polarity and confidence. No promotion or fresh holdout claim.',
             lineage='Pretrained SST-2 DistilBERT teacher and pretrained WordPiece; student lineage random initialization')
    put_json(a.out/'report.json',out);print(json.dumps(out,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fit','freeze','dev'])
    for name in ('data','base','out','prior'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();cpu(1)
    {'prepare':prepare,'fit':core.run_fit,'freeze':core.freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
