"""Train-fit-only OOF teacher distillation into a random-init IMDb neural model."""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from .data import sha256
from .research_hybrid import HybridReview,atomic_npz,build_dataset,checkpoint,infer,pack
from .research_imdb import cleaned,complete,key,metrics,read_train,scaler,split_groups,vec_for,weight
from .util import cpu,get_json,put_json


def folds_for(texts,salt,folds):
    return np.asarray([int.from_bytes(hashlib.sha256((salt+key(t)).encode()).digest()[:8],'big')%folds for t in texts])


def oof(a,cfg):
    labels=get_json(a.lexical/'lexical-report.json')['runs']; base=min((r for r in labels if r['feature']=='word'),key=lambda r:(-r['dev']['accuracy'],r['dev']['loss'],r['name']))
    teacher=a.lexical/base['name']; assert complete(teacher)
    lock=dict(teacher_vocab_sha256=sha256(teacher/'vocab.json'),model=base['name']); path=a.out/'oof-teacher.npz'; state=a.out/'teacher.json'
    if state.exists():
        record=get_json(state)
        if record['lock']!=lock or record['target_sha256']!=sha256(path):raise ValueError('Changed OOF teacher targets')
        with np.load(path,allow_pickle=False) as z:return z['targets'].copy()
    x,y=read_train(a.train_file); fi,_,_=split_groups(x,y,get_json(a.split_config)); docs=[x[i] for i in fi]
    fold=folds_for(docs,cfg['fold_salt'],cfg['folds']); v=vec_for(base['view'],vocab=get_json(teacher/'vocab.json')); raw=v.transform([cleaned(t) for t in docs]); yt=y[fi]
    logits=np.full(len(y),np.nan,dtype=np.float32); started=time.monotonic(); ns=[]
    for k in range(cfg['folds']):
        tr=fold!=k; dv=fold==k; s=scaler(raw[tr],yt[tr],base['mode']); teach=LogisticRegression(solver='liblinear',C=base['C'],random_state=17,max_iter=1000,tol=1e-5).fit(weight(raw[tr],s,base['mode']),yt[tr]); guess=teach.decision_function(weight(raw[dv],s,base['mode'])); logits[fi[dv]]=guess; ns.append(dict(fold=k,rows=int(dv.sum()),metrics=metrics(yt[dv],guess)));print('OOF teacher fold',k,ns[-1]['metrics']['accuracy'],flush=True)
    assert not np.isnan(logits[fi]).any() and len(np.flatnonzero(np.isfinite(logits)))==len(fi)
    atomic_npz(path,targets=logits);put_json(state,dict(lock=lock,folds=ns,seconds=time.monotonic()-started,target_sha256=sha256(path),original_dev_targets=False));return logits


def fit(a,mode,x,data,targets,vocab,cfg,arch):
    d=a.out/mode; d.mkdir(exist_ok=True); done=d/'done.json'
    if done.exists():
        r=get_json(done); assert sha256(d/'model.safetensors')==r['model_sha256'];return r
    spec=dict(seed=cfg['seed'],mode='sparse',features=x.shape[1],vocab=vocab,arch=arch); torch.manual_seed(cfg['seed'])
    model=HybridReview(x.shape[1],vocab,arch,'sparse'); opt=torch.optim.Adagrad(model.lexical.parameters(),lr=cfg['lexical_lr']); dense=torch.optim.AdamW([p for k,p in model.named_parameters() if not k.startswith('lexical.')],lr=cfg['neural_lr'],weight_decay=.01)
    seq=data['sequences']; y=data['labels']; fi=data['train']; vi=data['dev']; bs=arch['batch']; t=cfg['temperature']; q=cfg['kd_weight']; cp=d/'local-resume.pt'; ep0=1;j0=0;hist=[];best=None;spent=0.
    if cp.exists():
        z=torch.load(cp,map_location='cpu',weights_only=True); model.load_state_dict(z['m']);opt.load_state_dict(z['opt']);dense.load_state_dict(z['dense']);torch.random.set_rng_state(z['rng']);ep0=z['epoch'];j0=z['position'];hist=z['hist'];best=z['best'];spent=z['seconds']
    started=time.monotonic()
    def persist(ep,j):checkpoint(cp,dict(m=model.state_dict(),opt=opt.state_dict(),dense=dense.state_dict(),rng=torch.random.get_rng_state(),epoch=ep,position=j,hist=hist,best=best,seconds=spent+time.monotonic()-started))
    for ep in range(ep0,cfg['epochs']+1):
        order=np.random.default_rng(cfg['seed']+ep).permutation(fi);model.train()
        for j,offset in enumerate(range(0,len(fi),bs)):
            if ep==ep0 and j<j0:continue
            ix=order[offset:offset+bs];opt.zero_grad(set_to_none=True);dense.zero_grad(set_to_none=True);score=model(*pack(x,seq,ix)); hard=F.binary_cross_entropy_with_logits(score,torch.from_numpy(y[ix].astype(np.float32)));loss=hard
            if mode=='sparse-oof-kd':
                z=torch.from_numpy(targets[ix]).clamp(-cfg['margin_clip'],cfg['margin_clip']);loss=(1-q)*hard+q*t*t*F.binary_cross_entropy_with_logits(score/t,(z/t).sigmoid())
            loss.backward();opt.step();dense.step()
            if (j+1)%32==0:persist(ep,j+1)
        p=infer(model,x,seq,vi,bs);rec=dict(epoch=ep,dev=metrics(y[vi],p));hist.append(rec)
        if best is None or (-rec['dev']['accuracy'],rec['dev']['loss'],ep)<(-best['dev']['accuracy'],best['dev']['loss'],best['epoch']):
            name=f'epoch-{ep}.safetensors'; tmp=d/'model.part';save_file(model.state_dict(),str(tmp));tmp.replace(d/name);best=dict(rec,file=name)
        persist(ep+1,0); print(mode,ep,rec['dev']['accuracy'],flush=True)
    p=d/'model.safetensors';tmp=p.with_suffix('.part');tmp.write_bytes((d/best['file']).read_bytes());tmp.replace(p)
    r=dict(name=mode,spec=spec,best=best,history=hist,model_sha256=sha256(p),charged_checkpoint_wall_seconds=spent+time.monotonic()-started)
    put_json(done,r);return r


def run(a):
    cfg=get_json(a.config); arch=get_json(a.arch); split=get_json(a.split_config);cpu(1);a.out.mkdir(parents=True,exist_ok=True)
    lock=dict(source=sha256(Path(__file__)),protocol=sha256(a.config),arch=sha256(a.arch),split=sha256(a.split_config),neural_lock=sha256(a.neural/'lock.json'),lexical_report=sha256(a.lexical/'lexical-report.json'))
    p=a.out/'lock.json'
    if p.exists() and get_json(p)!=lock:raise ValueError('Changed OOF neural protocol')
    put_json(p,lock);x,data,vocab=build_dataset(a.train_file,split,arch,a.neural)
    with threadpool_limits(limits=1):
        targets=oof(a,cfg);runs=[fit(a,mode,x,data,targets,vocab,cfg,arch) for mode in cfg['arms']]
    put_json(a.out/'report.json',dict(lock=lock,teacher=get_json(a.out/'teacher.json'),runs=runs,test_opened=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('train-file','lexical','neural','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-imdb-oof-v1.json'));p.add_argument('--arch',type=Path,default=Path('configs/research-imdb-neural-v1.json'));p.add_argument('--split-config',type=Path,default=Path('configs/research-imdb-v1.json'))
    run(p.parse_args())


if __name__=='__main__':main()
