"""Train-only step and durable recovery primitives. No evaluation entry point."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import os
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from cpu_sentiment import repr_train as rt
from cpu_sentiment.kd_cache import digest
from cpu_sentiment.model import batchize
from cpu_sentiment.scratch_plus import batches
from cpu_sentiment.util import seed_all, rss_mb
import frozen_cache as cache
from frozen_cache import check, read, sha256
from paired_core import ARMS, SEEDS, EXTRA, paired_pass, objective


@dataclass(frozen=True)
class Layout:
    expanded:int=4830
    roots:int=252
    stride:int=230
    root_stride:int=63
    per_pass:int=690
    root_pass:int=63

    @property
    def total(self):return self.expanded+self.roots

    @property
    def boundaries(self):
        return (list(range(self.stride,self.expanded,self.stride))+[self.expanded]+
                list(range(self.expanded+self.root_stride,self.total,self.root_stride))+[self.total])


@dataclass
class Corpus:
    seq:list
    gold:np.ndarray
    source:list
    roots:list
    targets:object
    types:torch.Tensor

    def validate(self,cfg):
        n=len(self.gold)
        check(self.gold.dtype==np.uint8 and self.gold.shape==(n,) and n>0 and int(self.gold.max())<=1,'gold layout')
        check(len(self.seq)==n+len(self.source) and len(set(self.source))==len(self.source),'source layout')
        for ix in (self.source,self.roots):
            check(len(ix)==len(set(ix)) and all(type(i) is int and 0<=i<n for i in ix),'index bounds')
        check(all(cache.es.one_piece(self.seq[s],self.seq[n+j]) for j,s in enumerate(self.source)),'pair misalignment')
        arch=cfg['arch']
        check(self.types.shape==(arch['vocab_size'],arch['width']) and torch.isfinite(self.types).all(),'lexical targets')
        check(all(2<len(v)<=arch['max_len'] and all(0<i<arch['vocab_size'] for i in v) for v in self.seq),'input range')

    def expand(self,ix,views,arm):
        n=len(self.gold)
        check(arm in ARMS and 0<len(ix)<=96 and len(views)==EXTRA and len(set(views))==EXTRA and
              all(type(i) is int and 0<=i<n for i in ix) and
              all(type(j) is int and 0<=j<len(self.source) for j in views),'batch indices')
        aux=[self.source[j] if arm=='replay' else n+j for j in views]
        # The same list indexes tokens and cached targets. Gold has no edited entries.
        indices=ix+aux
        ids,mask=batchize([self.seq[i] for i in indices])
        y=torch.tensor(self.gold[ix],dtype=torch.long)
        t,z=self.targets.pick(indices,ids.size(1),True)
        check(t.shape==(len(indices),2) and z.shape[:3]==(*mask.shape,2),'target alignment')
        return ids,mask,y,t,z


def plan(data,seed,expected):
    """Regenerate all passes including the original local root indices, then map to cache indices."""
    check(seed in SEEDS,'seed')
    gold=list(zip(data.seq[:len(data.gold)],data.gold.tolist()))
    roots=[gold[i] for i in data.roots]
    lens=[len(s) for s in data.seq[len(gold):]]
    full=[];views=Counter();hashes={'expanded':[],'root':[]}
    for e in range(1,8):
        parts=paired_pass(gold,lens,seed,e)
        check(sorted(i for a,_ in parts for i in a)==list(range(len(gold))),'expanded coverage')
        flat=[j for _,b in parts for j in b]
        check(len(flat)==len(set(flat))==8280 and min(flat)>=0 and max(flat)<len(lens),'auxiliary coverage')
        views.update(flat);hashes['expanded'].append(digest(parts));full.extend(parts)
    check(len(views)==cache.EDIT and set(views.values())=={6,7},'auxiliary repetitions')
    for e in range(1,5):
        parts=batches(roots,96,seed*10000+e)
        check(len(parts)==63 and sorted(i for a in parts for i in a)==list(range(len(roots))),'root coverage')
        hashes['root'].append(digest(parts));full.extend(([data.roots[i] for i in a],[]) for a in parts)
    check(hashes==expected and len(full)==5082,'pass hashes')
    return full


def tensor_hash(t):
    a=t.detach().cpu().contiguous()
    h=hashlib.sha256(str((str(a.dtype),list(a.shape))).encode());h.update(a.numpy().tobytes());return h.hexdigest()


def module_hash(state):return digest({k:tensor_hash(v) for k,v in state.items()})


def lr_at(cfg,layout,step):
    check(type(step) is int and 0<=step<layout.total,'schedule bounds')
    exp=step<layout.expanded
    total=layout.expanded if exp else layout.roots
    n=step if exp else step-layout.expanded
    warm=max(1,round(.07*total));base=cfg['learning_rate' if exp else 'root_learning_rate']
    ratio=(n+1)/warm if n<warm else .19+.81*(1+math.cos(math.pi*(n-warm)/max(1,total-warm-1)))/2
    return base*ratio


def verify_state_dict(actual,reference):
    check(set(actual)==set(reference),'tensor inventory')
    for k,t in actual.items():
        check(type(t) is torch.Tensor and t.shape==reference[k].shape and t.dtype==reference[k].dtype
              and torch.isfinite(t).all(),'tensor layout or value')


def validate_optimizer(value,opt,step,lr):
    ref=opt.state_dict();groups=value['param_groups']
    check(set(value)=={'state','param_groups'} and len(groups)==1,'optimizer groups')
    check(groups[0]==dict(ref['param_groups'][0],lr=lr),'optimizer hyperparameters')
    ids=groups[0]['params'];params=opt.param_groups[0]['params']
    check(len(set(ids))==len(ids)==len(params) and set(value['state'])==set(ids),'optimizer identity')
    for ix,p in zip(ids,params):
        entry=value['state'][ix]
        check(set(entry)=={'step','exp_avg','exp_avg_sq'},'optimizer moments')
        t=entry['step']
        check(type(t) is torch.Tensor and t.shape==() and t.dtype==torch.float32 and t.item()==step,'optimizer step')
        verify_state_dict({k:entry[k] for k in ('exp_avg','exp_avg_sq')},{'exp_avg':p,'exp_avg_sq':p})
        check((entry['exp_avg_sq']>=0).all(),'invalid second moment')


class Engine:
    def __init__(self,cfg,layout,seed,arm):
        check(arm in ARMS and seed in SEEDS,'arm or seed')
        self.cfg,self.layout,self.seed,self.arm=cfg,layout,seed,arm
        self.student,self.head=rt.init(cfg,seed)
        self.start=digest([module_hash(self.student.state_dict()),module_hash(self.head.state_dict())])
        self.step=0;self.trace=[];self.stats=[];self.set_phase(True)

    def set_phase(self,expanded):
        self.opt=rt.optimizer(self.student,self.head,'feature' if expanded else 'ce',
                              self.cfg['learning_rate' if expanded else 'root_learning_rate'],self.cfg)
        self.student.train();self.head.train()

    def update(self,data,batch):
        j=self.step;l=self.layout;cfg=self.cfg;main,views=batch
        check(0<=j<l.total,'step bounds')
        exp=j<l.expanded
        if j==l.expanded:self.set_phase(False)  # fresh AdamW at the root boundary
        local=j if exp else j-l.expanded
        per=l.per_pass if exp else l.root_pass
        if local%per==0:seed_all(self.seed*10000+local//per+1+(0 if exp else 1000))
        rate=lr_at(cfg,l,j);self.opt.param_groups[0]['lr']=rate
        self.opt.zero_grad(set_to_none=True)
        if exp:
            ids,mask,gold,t,z=data.expand(main,views,self.arm)
        else:
            check(not views and 0<len(main)<=96 and all(type(i) is int and 0<=i<len(data.gold) for i in main),'root batch')
            ids,mask=batchize([data.seq[i] for i in main]);gold=torch.tensor(data.gold[main],dtype=torch.long)
        before=tensor_hash(torch.get_rng_state());aux_rng=None
        if exp:
            out,middle,last=self.student(ids,mask,features=True)
            sample=torch.randint(104,cfg['arch']['vocab_size'],(256,));aux_rng=tensor_hash(sample)
            types=torch.cat((ids[mask].unique(),sample))
            lex=(1-F.cosine_similarity(self.student.tokens(types),data.types[types].float(),dim=1)).mean()
            loss=objective(out,middle,last,mask,self.head,gold,t,z,lex,cfg,self.arm,j)
        else:
            loss=F.cross_entropy(self.student(ids,mask),gold,label_smoothing=cfg['smoothing'])
        check(torch.isfinite(loss),'nonfinite loss');loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.opt.param_groups[0]['params'],1.,error_if_nonfinite=True)
        self.opt.step()
        after=tensor_hash(torch.get_rng_state())
        self.trace.append(digest([j,before,after,aux_rng,list(ids.shape),tensor_hash(mask),digest(batch)]))
        self.stats.append([float(loss.detach()),float(norm),rate]);self.step+=1

    def snapshot(self,binding):
        return dict(binding=binding,step=self.step,initial=self.start,student=self.student.state_dict(),
                    head=self.head.state_dict(),optimizer=self.opt.state_dict(),rng=torch.get_rng_state(),
                    trace=self.trace,stats=self.stats)

    def restore(self,state,binding,want):
        check(set(state)=={'binding','step','initial','student','head','optimizer','rng','trace','stats'},'snapshot fields')
        check(state['binding']==binding and type(state['step']) is int and state['step']==want and
              want in self.layout.boundaries and state['initial']==self.start,'checkpoint identity')
        check(len(state['stats'])==len(state['trace'])==want and all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x)
              for x in state['trace']),'history')
        for j,row in enumerate(state['stats']):
            check(len(row)==3 and all(type(x) is float and math.isfinite(x) for x in row)
                  and row[1]>=0 and row[2]==lr_at(self.cfg,self.layout,j),'diagnostics')
        verify_state_dict(state['student'],self.student.state_dict());verify_state_dict(state['head'],self.head.state_dict())
        exp=want<=self.layout.expanded
        self.set_phase(exp)
        validate_optimizer(state['optimizer'],self.opt,want if exp else want-self.layout.expanded,lr_at(self.cfg,self.layout,want-1))
        rng=state['rng'];check(rng.dtype==torch.uint8 and rng.shape==torch.get_rng_state().shape,'RNG shape')
        self.student.load_state_dict(state['student']);self.head.load_state_dict(state['head'])
        self.opt.load_state_dict(state['optimizer']);torch.set_rng_state(rng)
        self.step=want;self.trace=state['trace'];self.stats=state['stats']


def write_checkpoint(folder,engine,binding,prev,elapsed,process):
    """Payload and digest record move into place together, with caller holding writer lock."""
    step=engine.step
    check(step in engine.layout.boundaries,'checkpoint boundary')
    # Validate Adam moments and every tensor even for a run never interrupted.
    exp=step<=engine.layout.expanded
    validate_optimizer(engine.opt.state_dict(),engine.opt,step if exp else step-engine.layout.expanded,
                       lr_at(engine.cfg,engine.layout,step-1))
    for component in (engine.student,engine.head):
        check(all(torch.isfinite(v).all() for v in component.state_dict().values()),'nonfinite checkpoint parameter')
    dest=folder/f'step-{step:04d}';check(not dest.exists(),'existing checkpoint')
    tmp=folder/f'.pending-step-{step:04d}-{time.time_ns()}';tmp.mkdir()
    payload=tmp/'state.pt';state=engine.snapshot(binding)
    with payload.open('xb') as f:
        torch.save(state,f);f.flush();os.fsync(f.fileno())
    rec=dict(binding=binding,previous=prev,step=step,payload=sha256(payload),initial=engine.start,
             student=module_hash(state['student']),head=module_hash(state['head']),trace=digest(state['trace']),
             diagnostics=digest(state['stats']),rng=tensor_hash(state['rng']),peak_mib=rss_mb(),
             seconds=elapsed(),process_cpu_s=process())
    check(rec['seconds']>=0 and rec['process_cpu_s']>=0,'timing')
    cache.bind(tmp/'record.json',rec);tmp.rename(dest);cache.fsync_dir(folder)
    return sha256(dest/'record.json')


def history(folder,binding,layout):
    files=sorted(p for p in folder.iterdir() if p.name.startswith('step-'))
    check([p.name for p in files]==[f'step-{i:04d}' for i in layout.boundaries[:len(files)]],'checkpoint gap or extra step')
    prev=None;rows=[]
    for p,j in zip(files,layout.boundaries):
        check(not p.is_symlink() and p.is_dir() and {x.name for x in p.iterdir()}=={'state.pt','record.json'}
              and all(x.is_file() and not x.is_symlink() for x in p.iterdir()),'checkpoint contents')
        rec=read(p/'record.json')
        check(rec['step']==j and rec['binding']==binding and rec['previous']==prev and rec['payload']==sha256(p/'state.pt'),
              'checkpoint chain or payload')
        for name in ['seconds','process_cpu_s','peak_mib']:
            check(type(rec[name]) in (int,float) and math.isfinite(rec[name]) and rec[name]>=0,'checkpoint timings')
        prev=sha256(p/'record.json');rows.append(rec)
    return prev,rows


def resume(folder,engine,binding):
    prev,records=history(folder,binding,engine.layout)
    if not records:return None
    rec=records[-1];n=rec['step']
    state=torch.load(folder/f'step-{n:04d}'/'state.pt',map_location='cpu',weights_only=True)
    engine.restore(state,binding,n)
    check(module_hash(state['student'])==rec['student'] and module_hash(state['head'])==rec['head']
          and tensor_hash(state['rng'])==rec['rng'],'checkpoint tensor digest')
    for r in records:
        check(r['initial']==engine.start and digest(engine.trace[:r['step']])==r['trace'] and
              digest(engine.stats[:r['step']])==r['diagnostics'],'checkpoint history diverged')
    return prev
