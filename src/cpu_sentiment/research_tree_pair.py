"""Matched SST dev-only structural ranking using verified train-tree gold polarity reversals."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import Row,sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .repr_train import evaluate,save
from .research_ordinal import checkpoint
from .research_tree_audit import prepare
from .scratch_plus import hashes,tensor_batch
from .util import cpu,get_json,put_json,seed_all


def permutation(pairs,seed):
    clusters=defaultdict(list)
    for n,(root,_,_,parent,child) in enumerate(pairs):clusters[(parent>2,child>2)].append(n)
    rng=np.random.default_rng(seed); out=np.arange(len(pairs))
    for idx in clusters.values():
        order=np.array(idx); rng.shuffle(order)
        # Rotation keeps the exact multiset of child labels and texts matched.
        # Try reproducible shifts until no ranking relation is from the same train root.
        for shift in range(1,len(order)):
            roll=np.roll(order,shift)
            if all(pairs[k][0]!=pairs[m][0] for k,m in zip(order,roll)):
                out[order]=roll; break
        else:raise ValueError('No root-disjoint polarity-matched permutation')
    return out


def encode(tok,t,p):return list(zip(teacher_tokens(tok,t,p['max_length']),[r.label for r in t]))


def score_logits(model,data,ix):
    x,mask,y=tensor_batch(data,ix); return model(x,mask),y


def arm(a,name,base,pairs,p,c,r,dev,tok,pri,cfg):
    d=a.out/name;d.mkdir(exist_ok=True);done=d/'done.json'
    if done.exists():
        res=get_json(done)
        if hashes(d/'bundle')!=res['bundle_sha256']:raise ValueError('Tree-pair bundle changed')
        return res
    seed_all(cfg['seed']);m,_,meta=load_bundle(base);opt=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=.02)
    state=d/'resume.pt';ep0=1;j0=0;spent=0.;hist=[]
    if state.exists():
        z=torch.load(state,map_location='cpu',weights_only=True);m.load_state_dict(z['m']);opt.load_state_dict(z['optimizer']);torch.random.set_rng_state(z['rng']);ep0=z['epoch'];j0=z['position'];hist=z['history'];spent=z['seconds']
        print('resume',name,ep0,j0,flush=True)
    start=time.monotonic()
    def persist(e,j):checkpoint(state,dict(m=m.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),epoch=e,position=j,history=hist,seconds=spent+time.monotonic()-start))
    for e in range(ep0,cfg['epochs']+1):
        m.train();ts=time.monotonic(); rng=np.random.default_rng(cfg['seed']+e);order=rng.permutation(len(pairs)); shuffled=permutation(pairs,cfg['seed']+e)*1
        bb=cfg['batch_pairs']; rbs=cfg['roots_per_step']; root_order=rng.choice(len(r),size=((len(pairs)+bb-1)//bb)*rbs,replace=False)
        for j,start_idx in enumerate(range(0,len(order),bb)):
            if e==ep0 and j<j0:continue
            ix=order[start_idx:start_idx+bb];ix_c=ix if name=='true-parent-child' else shuffled[ix]
            opt.zero_grad(set_to_none=True)
            # All children are used exactly once per epoch in both arms; parent and root rows are identical.
            parent,yp=score_logits(m,p,ix);child,yc=score_logits(m,c,ix_c);root,yr=score_logits(m,r,root_order[j*rbs:(j+1)*rbs])
            if not torch.equal(yp,1-yc):raise ValueError('Gold polarity matching failed')
            pn=parent[:,1]-parent[:,0];cn=child[:,1]-child[:,0]
            ranking=F.softplus(cfg['margin']-(pn-cn)*(2*yp-1)).mean()
            loss=F.cross_entropy(root,yr)+cfg['pair_ce_weight']*.5*(F.cross_entropy(parent,yp)+F.cross_entropy(child,yc))+cfg['ranking_weight']*ranking
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            if (j+1)%cfg['checkpoint_every']==0:persist(e,j+1)
        hist.append(dict(epoch=e,seconds=time.monotonic()-ts,pairs=len(pairs),steps=(len(pairs)+bb-1)//bb)); persist(e+1,0);print(name,e,hist[-1]['seconds'],flush=True)
    score=evaluate(m,dev,pri['batch']);save(d/'bundle',m,base,dict(meta,research=dict(arm=name,phase='SST dev-only parent/child polarity ranking',init='continued prior random-origin student')))
    neg=re.compile(r"(?:\b(?:not|never|no|neither|nor|hardly|cannot|without)\b|n\s*['’]\s*t\b)",re.I)
    _,_,_,rows,_,_=inputs(a.data,pri); negate=[v for v,row in zip(dev,rows) if neg.search(row.text)]
    res=dict(arm=name,dev=score,negation_slice=evaluate(m,negate,pri['batch']),history=hist,charged_checkpoint_seconds=spent+time.monotonic()-start,bundle_sha256=hashes(d/'bundle'))
    put_json(done,res);print(name,'SST dev',score['accuracy'],'negation',res['negation_slice']['accuracy'],flush=True);return res


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','tree-a','tree-b','prior-run','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/research-sst-tree-pair-v1.json'));p.add_argument('--tree-config',type=Path,default=Path('configs/research-sst-tree-v1.json'));p.add_argument('--prior-config',type=Path,default=Path('configs/repr-prespecified.json'))
    a=p.parse_args();cfg=get_json(a.config);pri=get_json(a.prior_config);tc=get_json(a.tree_config);cpu(1);a.out.mkdir(parents=True,exist_ok=True)
    f=a.prior_run/'refinement-freeze.json';assert sha256(f)==cfg['base_freeze_sha256'];z=get_json(f)['deployment'];base=a.prior_run/z['record']['bundle'];assert hashes(base)==z['bundle_sha256']
    lock=dict(model=sha256(f),learning=sha256(a.config),data=sha256(a.tree_config),prior=sha256(a.prior_config),source=sha256(Path(__file__)),parser=sha256(Path(__file__).with_name('research_tree_audit.py')))
    l=a.out/'lock.json'
    if l.exists() and get_json(l)!=lock:raise ValueError('Changed locked SST tree pair protocol')
    put_json(l,lock); pre,audit=prepare(a.data,a.tree_a,a.tree_b,tc,pri);put_json(a.out/'audit.json',audit); print('matched tree pairs',audit,flush=True)
    m,tok,_=load_bundle(base); _,roots,_,dv,_,_=inputs(a.data,pri); rr=encode(tok,roots,pri);dd=encode(tok,dv,pri)
    pp=encode(tok,[Row(i,t,int(y>2)) for i,t,_,y,_ in pre],pri);cc=encode(tok,[Row(i,t,int(y>2)) for i,_,t,_,y in pre],pri)
    baseline=evaluate(m,dd,pri['batch']);del m
    results=[arm(a,k,base,pre,pp,cc,rr,dd,tok,pri,cfg) for k in cfg['arms']]
    put_json(a.out/'report.json',dict(lock=lock,audit=audit,baseline=baseline,runs=results,original_test_opened=False))


if __name__=='__main__':main()
