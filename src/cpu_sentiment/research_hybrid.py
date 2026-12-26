"""Random-init sparse residual vs local-context CNN, with epoch/batch resume."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file,save_file
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from .data import sha256
from .research_imdb import cleaned, metrics, read_train, scaler, split_groups, tokens, vec_for, weight
from .util import cpu,get_json,put_json


class HybridReview(nn.Module):
    def __init__(self,features,vocab,arch,mode):
        super().__init__()
        self.mode=mode
        self.lexical=nn.EmbeddingBag(features,arch['lexical_dim']+1,mode='sum',sparse=True,include_last_offset=True)
        nn.init.normal_(self.lexical.weight,std=.02)
        dim=arch['lexical_dim']; width=arch['channel_dim']
        total=dim
        if mode=='hybrid':
            self.words=nn.Embedding(vocab,width,padding_idx=0)
            nn.init.normal_(self.words.weight,std=.12)
            with torch.no_grad():self.words.weight[0].zero_()
            self.spatial=nn.Conv1d(width,width,5,padding=2,groups=width)
            self.mix=nn.Conv1d(width,width,1)
            total+=2*width
        self.deep=nn.Sequential(nn.LayerNorm(total),nn.Linear(total,64),nn.GELU(),nn.Dropout(arch['dropout']),nn.Linear(64,1))

    def forward(self,f,offsets,weight,t):
        h=self.lexical(f,offsets,per_sample_weights=weight); x=h[:,1:]
        if self.mode=='hybrid':
            active=t.ne(0).unsqueeze(1)
            v=self.words(t).transpose(1,2)
            v=F.gelu(self.mix(self.spatial(v))+v)
            a=(v*active).sum(-1)/active.sum(-1).clamp_min(1)
            b=v.masked_fill(~active,-1e4).amax(-1)
            b=torch.where(active.any(-1),b,torch.zeros_like(b))
            x=torch.cat((x,a,b),dim=1)
        return h[:,0]+self.deep(x).squeeze(1)


def sequence(text,vocab,limit):
    ts=tokens(text)
    if len(ts)>limit:
        front=(limit-1)//2
        ts=ts[:front]+[None]+ts[-(limit-front-1):]
    s=[(2 if t is None else vocab.get(t,1)) for t in ts] or [1]
    return s+[0]*(limit-len(s))


def atomic_npz(path,**kwargs):
    tmp=path.with_suffix('.part.npz'); np.savez_compressed(tmp,**kwargs); os.replace(tmp,path)


def build_dataset(train_file,split_cfg,arch,out):
    lock=dict(train=sha256(train_file),split=split_cfg,feature_count=arch['lexical_features'],
              tokens=arch['tokens'],sequence_limit=arch['sequence_limit'],source=sha256(Path(__file__)))
    store=out/'dataset'; check=store/'done.json'; store.mkdir(parents=True,exist_ok=True)
    names=('arrays.npz','sparse.npz','vocab.json','sparse-vocab.json','sparse-scale.npz','split-audit.json')
    if check.exists():
        m=get_json(check)
        if m['lock']!=lock or any(sha256(store/n)!=h for n,h in m['files'].items()):raise ValueError('Changed neural dataset')
    else:
        texts,y=read_train(train_file); fi,vi,audit=split_groups(texts,y,split_cfg); texts=[cleaned(t) for t in texts]
        fit=[texts[i] for i in fi]; counter=Counter(w for t in fit for w in tokens(t))
        ordered=sorted(counter,key=lambda w:(-counter[w],w))[:arch['tokens']]
        vocab={w:i+3 for i,w in enumerate(ordered)}
        seq=np.asarray([sequence(t,vocab,arch['sequence_limit']) for t in texts],dtype=np.int32)
        print('neural token dataset ready',seq.shape,flush=True)
        v=vec_for('nbneg',arch['lexical_features']); tr=v.fit_transform(fit); s=scaler(tr,y[fi],'nbneg'); del tr
        x=weight(v.transform(texts),s,'nbneg'); tmp=store/'sparse.part.npz'; sparse.save_npz(tmp,x); os.replace(tmp,store/'sparse.npz')
        atomic_npz(store/'arrays.npz',sequences=seq,train=fi,dev=vi,labels=y)
        atomic_npz(store/'sparse-scale.npz',scales=s)
        put_json(store/'sparse-vocab.json',{k:int(j) for k,j in v.vocabulary_.items()});put_json(store/'vocab.json',vocab)
        put_json(store/'split-audit.json',audit)
        put_json(check,dict(lock=lock,files={n:sha256(store/n) for n in names}))
        print('neural dataset committed',x.shape,x.nnz,flush=True)
    return sparse.load_npz(store/'sparse.npz'),dict(np.load(store/'arrays.npz',allow_pickle=False)),len(get_json(store/'vocab.json'))+3


def pack(x,seq,ix):
    t=x[ix]; return tuple(torch.from_numpy(v) for v in (t.indices,t.indptr,t.data,seq[ix]))


@torch.inference_mode()
def infer(m,x,seq,ix,batch):
    m.eval(); return np.concatenate([m(*pack(x,seq,ix[i:i+batch])).numpy() for i in range(0,len(ix),batch)])


def checkpoint(p,state):
    tmp=p.with_suffix('.part'); torch.save(state,tmp); os.replace(tmp,p)


def fit_arm(out,mode,seed,arch,x,data,vocab):
    run=out/f'{mode}-s{seed}'; run.mkdir(parents=True,exist_ok=True)
    spec=dict(seed=seed,mode=mode,features=x.shape[1],vocab=vocab,arch=arch)
    lp=run/'run.json'
    if lp.exists() and get_json(lp)!=spec:raise ValueError('Arm configuration changed')
    put_json(lp,spec); done=run/'done.json'
    if done.exists():
        r=get_json(done)
        if sha256(run/'model.safetensors')!=r['model_sha256']:raise ValueError('Selected neural model changed')
        return r
    torch.manual_seed(seed)
    model=HybridReview(x.shape[1],vocab,arch,mode)
    opt=torch.optim.Adagrad(model.lexical.parameters(),lr=arch['lexical_lr'])
    dense=torch.optim.AdamW([p for n,p in model.named_parameters() if not n.startswith('lexical.')],lr=arch['neural_lr'],weight_decay=.01)
    state_path=run/'local-resume.pt'; hist=[]; spent=0.; elapsed=0.; epoch=1; step=0; best=None
    if state_path.exists():
        st=torch.load(state_path,weights_only=True,map_location='cpu')
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); dense.load_state_dict(st['dense']); torch.random.set_rng_state(st['rng'])
        hist=st['hist']; spent=st['spent']; epoch=st['epoch']; step=st['step']; best=st['best']
        print(run.name,'resume epoch',epoch,'batch',step,flush=True)
    start=time.monotonic(); last=start; seq=data['sequences']; y=data['labels']; batch=arch['batch']; fi=data['train']; vi=data['dev']
    def save_state(ep,j):
        elapsed=time.monotonic()-start
        checkpoint(state_path,dict(model=model.state_dict(),opt=opt.state_dict(),dense=dense.state_dict(),rng=torch.random.get_rng_state(),
                       hist=hist,spent=spent+elapsed,epoch=ep,step=j,best=best))
    for ep in range(epoch,arch['epochs']+1):
        order=np.random.default_rng(seed+ep).permutation(fi); steps=math.ceil(len(order)/batch); model.train()
        for j in range(step if ep==epoch else 0,steps):
            ix=order[j*batch:(j+1)*batch]; opt.zero_grad(set_to_none=True); dense.zero_grad(set_to_none=True)
            z=model(*pack(x,seq,ix)); loss=F.binary_cross_entropy_with_logits(z,torch.from_numpy(y[ix].astype(np.float32)))
            loss.backward(); opt.step(); dense.step()
            if (j+1)%arch['checkpoint_every_batches']==0:save_state(ep,j+1)
            if time.monotonic()-last>=50:print(run.name,ep,j+1,'/',steps,flush=True); last=time.monotonic()
        margins=infer(model,x,seq,vi,batch); r=dict(epoch=ep,dev=metrics(y[vi],margins)); hist.append(r)
        print(run.name,ep,r['dev']['accuracy'],flush=True)
        if best is None or (-r['dev']['accuracy'],r['dev']['loss'],ep)<(-best['dev']['accuracy'],best['dev']['loss'],best['epoch']):
            name=f'epoch-{ep}.safetensors'; p=run/name; tmp=p.with_suffix('.part'); save_file(model.state_dict(),str(tmp)); os.replace(tmp,p)
            atomic_npz(run/f'epoch-{ep}-dev.npz',margins=margins); best=dict(r,file=name)
        save_state(ep+1,0); put_json(run/'history.json',hist)
    if best is None:raise ValueError('No checkpoint')
    p=run/'model.safetensors'; tmp=p.with_suffix('.part'); tmp.write_bytes((run/best['file']).read_bytes()); os.replace(tmp,p)
    r=dict(spec=spec,best=best,history=hist,charged_checkpoint_wall_seconds=spent+time.monotonic()-start,
           model_sha256=sha256(p),trainable_parameters=sum(p.numel() for p in model.parameters()))
    put_json(done,r); return r


def score_bundle(root,text):
    spec=get_json(root/'model.json'); vocab=get_json(root/'vocab.json'); lex=get_json(root/'sparse-vocab.json'); arch=spec['arch']
    with np.load(root/'sparse-scale.npz',allow_pickle=False) as z:s=z['scales'].copy()
    x=weight(vec_for('nbneg',vocab=lex).transform([cleaned(t) for t in text]),s,'nbneg')
    seq=np.array([sequence(cleaned(t),vocab,arch['sequence_limit']) for t in text],dtype=np.int32)
    model=HybridReview(spec['features'],spec['vocab'],arch,spec['mode']); model.load_state_dict(load_file(str(root/'model.safetensors')))
    return infer(model,x,seq,np.arange(len(text)),arch['batch'])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--train-file',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-imdb-neural-v1.json'))
    p.add_argument('--split-config',type=Path,default=Path('configs/research-imdb-v1.json')); a=p.parse_args(); arch=get_json(a.config); sc=get_json(a.split_config)
    cpu(sc['threads']); a.out.mkdir(parents=True,exist_ok=True); l=a.out/'lock.json'
    lock=dict(module=sha256(Path(__file__)),protocol=sha256(a.config),lexical_module=sha256(Path(__file__).with_name('research_imdb.py')),split=sha256(a.split_config))
    if l.exists() and get_json(l)!=lock:raise ValueError('Changed neural code or protocol')
    put_json(l,lock); x,data,vocab=build_dataset(a.train_file,sc,arch,a.out)
    runs=[fit_arm(a.out,mode,seed,arch,x,data,vocab) for seed in arch['seeds'] for mode in arch['modes']]
    put_json(a.out/'neural-report.json',dict(lock=lock,runs=runs,test_opened=False))


if __name__=='__main__':main()
