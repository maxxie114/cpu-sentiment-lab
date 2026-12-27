"""Predeclared matched dropout-consistency continuation; train/internal and reused dev only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from .data import sha256
from .model import load_bundle
from .kd_cache import teacher_tokens
from .repr_data import inputs
from .repr_model import distill_loss
from .repr_train import evaluate, save
from .scratch_data import key
from .scratch_plus import batches, tensor_batch, hashes
from .util import cpu, get_json, put_json, seed_all, rss_mb

CFG = dict(seeds=[401,409], arms=['two-pass-control','rdrop'], batch=96, lr=0.000065,
           weight_decay=0.02, smoothing=0.025, self_weight=0.30, temperature=2.5,
           teacher_margin_cap=5.0, rdrop_weight=0.5, checkpoint_every=16, epochs=1)
EXPECTED = {'model.safetensors':'48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a',
            'vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
            'model.json':'dd091810de52da328706db3d1c2b101b9cbb7df338e30c644f75831da0118f3a'}


def symmetric_kl(a,b):
    pa,pb=F.softmax(a,dim=-1),F.softmax(b,dim=-1)
    la,lb=F.log_softmax(a,dim=-1),F.log_softmax(b,dim=-1)
    return 0.5*((pa*(la-lb)).sum(-1).mean()+(pb*(lb-la)).sum(-1).mean())


def objective(a,b,labels,anchor,weight):
    def loss(logits):
        ce=F.cross_entropy(logits,labels,label_smoothing=CFG['smoothing'])
        kd=distill_loss(logits,anchor,CFG)
        return (1-CFG['self_weight'])*ce+CFG['self_weight']*kd
    consistency=symmetric_kl(a,b)
    return 0.5*(loss(a)+loss(b))+weight*consistency,consistency


def data_fingerprint(rows):
    return hashlib.sha256(json.dumps([[r.id,key(r.text),r.label] for r in rows],separators=(',',':')).encode()).hexdigest()


def input_lock(a):
    actual=hashes(a.base)
    for name,expected in EXPECTED.items():
        if actual.get(name)!=expected: raise ValueError('Fixed candidate hash mismatch: '+name)
    forbidden=list(a.data.rglob('*.test'))
    if forbidden: raise ValueError('Test files forbidden in input directory')
    paths=['sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev','train-00000-of-00001.parquet']
    paths_source=['data.py','scratch_data.py','scratch_plus.py','model.py','repr_data.py','repr_model.py','repr_train.py','kd_cache.py','rdrop_continuation.py']
    source=Path(__file__).parent
    return dict(protocol=CFG, base=EXPECTED, dataset={p:sha256(a.data/p) for p in paths},
                prior_config=sha256(a.prior), source={p:sha256(source/p) for p in paths_source},
                lineage='Random-initialized Transformer; inherits pretrained DistilBERT SST-2 supervision and pretrained WordPiece vocabulary',
                old_tests_opened=False)


def lock(a):
    a.out.mkdir(parents=True,exist_ok=True)
    l=input_lock(a); p=a.out/'lock.json'
    if p.exists():
        if get_json(p)!=l: raise ValueError('Locked code, config, model or data changed')
    else: put_json(p,l)
    return l


def load_data(a):
    cfg=get_json(a.prior)
    _,roots,internal,dev,_,audit=inputs(a.data,cfg)
    _,tok,_=load_bundle(a.base)
    def enc(rows): return list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]))
    train=enc(roots); valid=enc(internal)
    return roots,internal,dev,train,valid,audit


@torch.inference_mode()
def predict(model,data,batch):
    model.eval(); out=torch.empty((len(data),2))
    for ix in batches(data,batch):
        ids,mask,_=tensor_batch(data,ix); out[ix]=model(ids,mask)
    return out


def atomic_torch(path,obj):
    temp=path.with_suffix('.tmp');torch.save(obj,temp);os.replace(temp,path)


def run_fit(a):
    lock(a)
    if (a.out/'freeze.json').exists(): raise ValueError('Study already frozen; do not fit again')
    roots,internal,dev,train,valid,audit=load_data(a)
    identity=dict(roots=data_fingerprint(roots),internal=data_fingerprint(internal),
                  n_roots=len(roots),n_internal=len(internal),n_dev=len(dev), audit=audit)
    q=a.out/'data-audit.json'
    if q.exists() and get_json(q)!=identity: raise ValueError('Training row identity changed')
    if not q.exists(): put_json(q,identity)
    cache=a.out/'anchor.safetensors'; cacheinfo=a.out/'anchor.json'
    if cache.exists() and cacheinfo.exists():
        info=get_json(cacheinfo)
        if info['sha256']!=sha256(cache) or info['rows_sha256']!=identity['roots']: raise ValueError('Anchor cache mismatch')
        anchor=load_file(str(cache))['logits']
    elif cache.exists() or cacheinfo.exists(): raise ValueError('Incomplete cache: inspect before resuming')
    else:
        model,_,_=load_bundle(a.base);anchor=predict(model,train,CFG['batch']);del model
        tmp=cache.with_suffix('.tmp');save_file({'logits':anchor.contiguous()},str(tmp));os.replace(tmp,cache)
        put_json(cacheinfo,dict(sha256=sha256(cache),rows_sha256=identity['roots'],source=EXPECTED['model.safetensors'],shape=list(anchor.shape)))
    if tuple(anchor.shape)!=(len(train),2): raise ValueError('Wrong anchor shape')
    for seed in CFG['seeds']:
      for arm in CFG['arms']:
        d=a.out/'arms'/f'{arm}-{seed}';d.mkdir(parents=True,exist_ok=True);done=d/'done.json'
        if done.exists():
            if get_json(done)['bundle_sha256']!=hashes(d/'bundle'): raise ValueError('Completed bundle changed')
            print('skip complete',arm,seed,flush=True);continue
        seed_all(seed);model,_,meta=load_bundle(a.base);model.train()
        optim=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'],fused=True)
        checkpoint=d/'resume.pt'; start_index=0;previous=0.; sums=[0.,0.]
        if checkpoint.exists():
            s=torch.load(checkpoint,map_location='cpu',weights_only=True)
            model.load_state_dict(s['model']);optim.load_state_dict(s['optimizer']);torch.random.set_rng_state(s['rng'])
            start_index=s['next_batch'];previous=s['seconds'];sums=s['sums']; print('resume',arm,seed,start_index,flush=True)
        started=time.monotonic();plan=batches(train,CFG['batch'],seed)
        if start_index>len(plan): raise ValueError('Invalid resume index')
        for j,ix in enumerate(plan):
            if j<start_index:continue
            ids,mask,y=tensor_batch(train,ix);optim.zero_grad(set_to_none=True)
            logits1=model(ids,mask);logits2=model(ids,mask)
            value,cons=objective(logits1,logits2,y,anchor[ix],0. if arm=='two-pass-control' else CFG['rdrop_weight'])
            if not torch.isfinite(value):raise ValueError('Nonfinite loss')
            value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
            sums[0]+=float(value.detach());sums[1]+=float(cons.detach())
            if (j+1)%CFG['checkpoint_every']==0 or j+1==len(plan):
                atomic_torch(checkpoint,dict(model=model.state_dict(),optimizer=optim.state_dict(),rng=torch.random.get_rng_state(),
                           next_batch=j+1,seconds=previous+time.monotonic()-started,sums=sums))
                print(arm,seed,'batch',j+1,'/',len(plan),flush=True)
        metrics=evaluate(model,valid,CFG['batch'])
        metadata=dict(meta,research=dict(stage='reused train-internal dropout-consistency continuation',arm=arm,seed=seed,
                                         base_weights_sha256=EXPECTED['model.safetensors'],teacher='frozen seed-201 student; inherits pretrained DistilBERT'))
        save(d/'bundle',model,a.base,metadata)
        record=dict(arm=arm,seed=seed,internal=metrics,updates=len(plan),mean_objective=sums[0]/len(plan),
                    mean_consistency=sums[1]/len(plan),seconds=previous+time.monotonic()-started,
                    peak_rss_mib=rss_mb(),bundle_sha256=hashes(d/'bundle'))
        put_json(done,record);print('complete',arm,seed,'internal',metrics['accuracy'],flush=True)


def freeze(a):
    lock(a); p=a.out/'freeze.json'
    if p.exists(): raise ValueError('Freeze already exists; preserve it')
    if (a.out/'dev-opened.json').exists():raise ValueError('Development already opened; cannot freeze')
    arms=[]
    for seed in CFG['seeds']:
      for arm in CFG['arms']:
        d=a.out/'arms'/f'{arm}-{seed}';r=get_json(d/'done.json')
        if r['bundle_sha256']!=hashes(d/'bundle'):raise ValueError('Bundle checksum mismatch')
        arms.append(r)
    # Exactly fixed: higher train-internal accuracy, then lower internal loss, then arm/seed.
    selected=sorted(arms,key=lambda r:(-r['internal']['accuracy'],r['internal']['loss'],r['arm'],r['seed']))[0]
    put_json(p,dict(arms=arms,exploratory_nominee=dict(arm=selected['arm'],seed=selected['seed']),
                    ranking='reused train-internal accuracy, then loss, then arm and seed',
                    independent_evaluation_nominee='unchanged fixed random-201',original_test_opened=False))
    print('freeze',sha256(p),'exploratory nominee',selected['arm'],selected['seed'],flush=True)


def dev(a):
    lock(a); f=a.out/'freeze.json';fr=get_json(f);marker=a.out/'dev-opened.json'
    for r in fr['arms']:
        if hashes(a.out/'arms'/f"{r['arm']}-{r['seed']}"/'bundle')!=r['bundle_sha256']:raise ValueError('Frozen bundle changed')
    marker_data=dict(freeze_sha256=sha256(f),split='original repeatedly reused SST development, not fresh',original_test_opened=False)
    if marker.exists():
        if get_json(marker)!=marker_data:raise ValueError('Dev marker mismatch')
    else:put_json(marker,marker_data)
    _,_,rows,_,_,_=load_data(a);_,tok,_=load_bundle(a.base)
    data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows]);keys=[key(r.text) for r in rows]
    groups={v:i for i,v in enumerate(sorted(set(keys)))};gid=np.array([groups[v] for v in keys]);ng=len(groups)
    results={}; predictions={}
    records=[dict(arm='fixed-random-201',seed=201)]+[dict(arm=r['arm'],seed=r['seed']) for r in fr['arms']]
    for r in records:
        name=f"{r['arm']}-{r['seed']}"; p=a.out/'dev'/f'{name}.json';p.parent.mkdir(exist_ok=True)
        modelpath=a.base if r['arm']=='fixed-random-201' else a.out/'arms'/name/'bundle'
        if p.exists():res=get_json(p)
        else:
            model,_,_=load_bundle(modelpath);logits=predict(model,data,CFG['batch']);pred=logits.argmax(-1).tolist()
            res=dict(name=name,predictions=pred,accuracy=float(np.mean(np.array(pred)==gold)),correct=int(sum(np.array(pred)==gold)),n=len(gold),
                     cross_entropy=float(F.cross_entropy(logits,torch.tensor(gold)).item()),model_sha256=sha256(modelpath/'model.safetensors'))
            put_json(p,res)
        if len(res['predictions'])!=len(gold) or res['model_sha256']!=sha256(modelpath/'model.safetensors'):raise ValueError('Cached prediction mismatch')
        predictions[name]=np.array(res.pop('predictions'));results[name]=res
    rng=np.random.default_rng(20261227); comparisons=[]
    for seed in CFG['seeds']:
        c=predictions[f'two-pass-control-{seed}']==gold;t=predictions[f'rdrop-{seed}']==gold;diff=t.astype(float)-c.astype(float)
        sums=np.bincount(gid,weights=diff,minlength=ng);counts=np.bincount(gid,minlength=ng);bs=[]
        for _ in range(10000):
            ix=rng.integers(0,ng,size=ng);bs.append(sums[ix].sum()/counts[ix].sum())
        comparisons.append(dict(seed=seed,rdrop_minus_control=float(diff.mean()),paired_group_bootstrap_95=np.quantile(bs,[.025,.975]).tolist()))
    put_json(a.out/'report.json',dict(freeze_sha256=sha256(f),split=marker_data['split'],results=results,paired=comparisons,
             cohort='historical train roots; reused train-internal selection; inherited teacher distillation',original_test_opened=False))
    print(json.dumps(get_json(a.out/'report.json'),indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','freeze','dev']);
    for arg in ('data','base','out','prior'):p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();cpu(1)
    {'fit':run_fit,'freeze':freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
