"""Matched, label-free, factorial teacher-response supervision plus authentic training roots."""
import hashlib,math,random
from pathlib import Path
import torch,numpy as np
from torch.nn import functional as F
from cpu_sentiment.model import batchize
from cpu_sentiment.repr_model import WordPieceTransformer
from cpu_sentiment.util import seed_all
from frozen_cache import check,digest,read,sha256
from safetensors.torch import load_file
import clause_data as cd
import clause_run as cr
import engine as en

SCREEN='21c75f111dca16ae0a0d107872da2ffef4985bb884b18c3534d79e35759f8a15'
AUDIT='0b78f192cc350a8ead84bbe9e737ccf182cccb37613334c3b791aeda1f9172ef'
GATE='aac182c0674b57f13a0fe6d9f6f9b7650b587fd52410e7b6ffead1edb8bcddf1'
SEEDS=(557,563);NAMES=('557-null','557-true','563-true','563-null')
EPOCHS=4;STEPS=71;TOTAL=STEPS*EPOCHS
LR=.00018;WD=.02;SMOOTH=.035;CE=.75;LEVEL=1.
SIGNS=((1,1,1,1),(1,1,-1,-1),(1,-1,1,-1),(1,-1,-1,1))


def projection(x):
    check(x.ndim==2 and x.shape[1]==4 and len(x)>0 and torch.isfinite(x).all(),'factor matrix')
    return x@x.new_tensor(SIGNS).T/4


def coeff(logits):
    check(logits.ndim==3 and logits.shape[1:]==(4,2) and logits.dtype==torch.float32,'logits')
    return projection(torch.tanh((logits[:,:,1]-logits[:,:,0])/5))


def objective(pred,teacher,arm):
    check(arm in ('true','null') and teacher.shape==pred.shape and not teacher.requires_grad,'teacher input')
    v=coeff(pred);t=coeff(teacher);w=t*t.new_tensor([1.,1.,1.,float(arm=='true')]);return ((v-w)**2).sum(1).mean()


def prepare(a):
    file=a.screen;pin=cd.pin;spec=read(pin(file/'protocol.json',SCREEN));q=read(pin(file/'audit.json',AUDIT));rc=read(pin(file/'receipt.json',GATE));r=read(pin(file/'report.json',q['report']))
    check(q['protocol']==SCREEN==rc['protocol'] and q['receipt']==GATE and q['gate'] is r['summary']['eligible'] is True and not r['original_test_opened'] and r['reserved_scored']==0,'screen not eligible')
    check(cr.prepare(a)[1]==spec,'screen lock drift');cache=a.cache/'base';rec=read(pin(cache/'record.json',read(a.cache/'manifest.json')['base']))
    def arr(k):return np.load(pin(cache/(k+'.npy'),rec['arrays'][k]),allow_pickle=False,mmap_mode='r')
    idx=arr('root_ix');x=arr('tokens');lens=arr('lengths');y=arr('gold');roots=[(int(k),x[k,:lens[k]].tolist(),int(y[k])) for k in idx]
    pairs,_=cd.make_pairs(roots);hold={j for z in pairs[:cd.HOLD] for j in z[1:3]};gold=[(w,b) for i,w,b in roots if i not in hold]
    check(len(hold)==568 and len(gold)==5479 and not hold.intersection(j for z in pairs[cd.HOLD:] for j in z[1:3]),'source partition')
    seq=[cd.stimuli(n,p) for _,_,_,n,p in pairs];train=seq[cd.HOLD:];reserved=seq[:cd.HOLD]
    for tag,h in [('training',train),('reserved',reserved)]:check(digest([u for z in h for u in z])==spec['roster'][tag+'_digest'],'screen roster')
    target=torch.from_numpy(np.load(pin(file/'private'/'teacher.npy',rc['arrays']['teacher']),allow_pickle=False));check(target.dtype==torch.float32 and target.shape==(1133,4,2) and torch.isfinite(target).all(),'teacher cache')
    return gold,train,reserved,target,spec


def batches(lengths,steps,seed):
    n=len(lengths);check(n>=steps>0 and type(seed) is int,'steps');rg=random.Random(seed);order=list(range(n));rg.shuffle(order)
    # Shuffle small pools before grouping to save padding. Each pass covers all examples.
    size=(n+steps-1)//steps;check((n+size-1)//size==steps,'layout');out=[]
    for j in range(0,n,16*size):
        block=sorted(order[j:j+16*size],key=lengths.__getitem__);out.extend(block[i:i+size] for i in range(0,len(block),size))
    rg.shuffle(out);check(len(out)==steps and sorted(i for v in out for i in v)==list(range(n)),'pass');return out


def schedule(gold,train,seed):
    check(seed in SEEDS,'seed');s=[]
    for e in range(EPOCHS):
        u=batches([len(v) for v,_ in gold],STEPS,seed*100+2*e);v=batches([len(x[0]) for x in train],STEPS,seed*100+2*e+1);s.extend(list(zip(u,v)))
    check(len(s)==TOTAL,'schedule');return s


def rate(j):
    check(0<=j<TOTAL,'update count');warm=20
    return LR*((j+1)/warm if j<warm else .2+.4*(1+math.cos(math.pi*(j-warm)/(TOTAL-warm-1))))


def trainable(model):return {k:w for k,w in model.named_parameters() if w.requires_grad}

def make(arch,origin):
    seed_all(17003);m=WordPieceTransformer(**arch);m.load_state_dict(origin,strict=True);m.tokens.weight.requires_grad_(False)
    check(set(trainable(m))==set(origin)-{'tokens.weight'},'trainable inventory')
    return m,torch.optim.AdamW(list(trainable(m).values()),lr=LR,weight_decay=WD,fused=True)


def update(m,opt,arm,seed,j,gold,train,teacher,choice):
    real,pairs=choice
    if j%STEPS==0:seed_all(seed*10000+1+j//STEPS)
    lr=rate(j);opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
    ids,mask=batchize([gold[k][0] for k in real]);y=torch.tensor([gold[k][1] for k in real],dtype=torch.long)
    before=en.tensor_hash(torch.get_rng_state());m.train();ce=F.cross_entropy(m(ids,mask),y,label_smoothing=SMOOTH);(CE*ce).backward()
    mid=en.tensor_hash(torch.get_rng_state());m.eval();v,b=batchize([z for k in pairs for z in train[k]])
    z=m(v,b).reshape(len(pairs),4,2);loss=objective(z,teacher[pairs],arm);(LEVEL*loss).backward()
    after=en.tensor_hash(torch.get_rng_state());check(after==mid and before!=after,'dropout trace');check(torch.isfinite(ce) and torch.isfinite(loss) and m.tokens.weight.grad is None,'invalid gradient')
    norm=torch.nn.utils.clip_grad_norm_(list(trainable(m).values()),1.,error_if_nonfinite=True);opt.step()
    return digest([j,choice,before,mid,after,list(ids.shape),list(v.shape)]),[float(ce.detach()),float(loss.detach()),float(norm),lr]


def freeze_state(model,opt,name,bind,j,trace,stats):
    check(j==len(trace)==len(stats) and j>0 and j%STEPS==0,'state step')
    return dict(name=name,binding=bind,step=j,trainable={k:p.detach() for k,p in trainable(model).items()},optimizer=opt.state_dict(),frozen=en.tensor_hash(model.tokens.weight),rng=torch.get_rng_state(),trace=trace,stats=stats)


def restore(m,opt,q,name,bind,j):
    check(set(q)=={'name','binding','step','trainable','optimizer','frozen','rng','trace','stats'} and q['name']==name and q['binding']==bind,'state identity')
    check(q['step']==j==len(q['stats'])==len(q['trace']) and j>0 and j%STEPS==0 and j<=TOTAL,'step')
    check(q['frozen']==en.tensor_hash(m.tokens.weight),'frozen table');check(all(len(z)==4 and all(math.isfinite(x) and x>=0 for x in z) and z[3]==rate(k) for k,z in enumerate(q['stats'])),'stats')
    en.verify_state_dict(q['trainable'],trainable(m));en.validate_optimizer(q['optimizer'],opt,j,rate(j-1))
    params=dict(m.state_dict());params.update(q['trainable']);m.load_state_dict(params,strict=True);opt.load_state_dict(q['optimizer']);torch.set_rng_state(q['rng']);return list(q['trace']),list(q['stats'])
