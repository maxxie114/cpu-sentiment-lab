"""Five fresh inner teachers and a fixed soft loss. Input is restricted to the outer fit roster."""
from pathlib import Path
import os,math,time,hashlib,io
import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F
import linear as l
import components as cc
import net_core as c
from frozen_cache import check,save_new,encoded,sha256,digest,read
from cpu_sentiment.util import rss_mb

MIX=.35

def inputs(cache,s,prior):
    roots,ry,folds,words,y=c.prior.load(cache);f=c.make_fold(roots,ry,folds,words,y,0,prior['folds'][0]);ix=f['pair']['matched_block'];query=f['query'];n=len(roots)
    check(f['proof']==s['folds'][0] and len(query)==1175 and len(ix)==56863 and set(query).isdisjoint(ix) and c.arrayhash(sorted(ix))==prior['folds'][0]['methods']['purged']['fit_hash'],'outer membership')
    raw=roots+words;rows=[raw[i] for i in ix];roles=[i<n for i in ix];check(not set(rows).intersection(roots[i] for i in query) and sum(roles)==4872,'outer exclusion')
    inner,component=cc.split(rows);order,control=cc.rotate(rows,roles,f['labels'],inner)
    fit=dict(ids=ix,x=[[101,*w,102] for w in rows],lens=f['lengths'],y=f['labels'],roles=roles,inner=inner,order=order)
    return fit,dict(components=component,rotation=control),(query,([[101,*roots[i],102] for i in query],[int(ry[i]) for i in query]))

def paired(fit,prob):
    p=np.asarray(prob,dtype='<f4');n=len(fit['y']);idx=fit['order'];q=p[idx];check(p.shape==(n,) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and sorted(idx.tolist())==list(range(n)),'probabilities')
    groups={}
    for i,(f,r,y,w) in enumerate(zip(fit['inner'],fit['roles'],fit['y'],fit['x'])):
        key=(int(f),bool(r),int(y),len(w)-2);groups.setdefault(key,[]).append(i)
    for ids in groups.values():
        ordered=sorted(ids,key=lambda i:(hashlib.sha256(b'nested-control-v1:'+np.array(fit['x'][i][1:-1],dtype='<i4').tobytes()).digest(),i));check(np.array_equal(idx[ordered],np.roll(ordered,-(len(ordered)//2))) and np.array_equal(np.sort(p[ids]),np.sort(q[ids])),'rotation identity')
    check(np.array_equal(fit['inner'][idx],fit['inner']),'teacher leakage');change=np.abs(p.astype('f8')-q.astype('f8'));num=int((change>1e-5).sum());avg=float(change.mean());targets={'aligned':p,'rotated':q}
    return targets,dict(n=n,groups=len(groups),digests={k:l.bytes_hash(v,'<f4') for k,v in targets.items()},changed=num,mean_abs_change=avg,pass_variation=(num*5>=4*n and avg>.03))

def inner_scores(path,fit,s,pin,create=False):
    if create:path.mkdir()
    else:check(path.is_dir(),'missing teacher record')
    f=fit['inner'];plan=s['structure']['components'];check(cc.digest(f)==plan['assignment'] and cc.digest(fit['order'])==s['structure']['rotation']['rotation'],'inner assignment')
    check(c.arrayhash(fit['ids'])==s['sample']['methods']['matched_block']['ordered_hash'] and c.arrayhash(fit['y'])==s['sample']['labels_digest'],'outer slot binding')
    if create:keys,ptr=l.raw([w[1:-1] for w in fit['x']])
    result=[];prob=np.full(len(f),np.nan);seen=set();ys=np.asarray(fit['y'],dtype=np.int64);err=0.
    for rec in plan['folds']:
        j=rec['fold'];a=np.flatnonzero(f!=j);b=np.flatnonzero(f==j);check(cc.digest(a)==rec['fit_hash'] and cc.digest(b)==rec['query_hash'] and len(a)==rec['fit'] and len(b)==rec['query'] and set(a).isdisjoint(b) and seen.isdisjoint(b),'inner partition');seen.update(b)
        d=path/str(j);common=dict(protocol=pin,fold=j,fit=len(a),query=len(b),fit_hash=cc.digest(a),query_hash=cc.digest(b))
        if create:
            t=time.monotonic();proc=time.process_time();d.mkdir();v,x,un=l.build(keys,ptr,a);_,z,unknown=l.build(keys,ptr,b,v);check(un==0,'fit dictionary');u,w,scale=l.maps(x,z,ys[a],'ratio');first,second,proof=l.fit(u,w,ys[a]);del x,z,u,w
            for k,z0 in [('primary',first),('alternate',second)]:
                with (d/(k+'.npy')).open('xb') as fp:np.save(fp,z0,allow_pickle=False);fp.flush();os.fsync(fp.fileno())
            r=dict(**common,width=len(v),unknown=unknown,vocab=cc.digest(v),scale=scale,numerics=proof,primary=sha256(d/'primary.npy'),alternate=sha256(d/'alternate.npy'),wall_s=time.monotonic()-t,cpu_s=time.process_time()-proc,peak_mib=rss_mb())
            save_new(d/'record.json',encoded(r));print('inner',j,len(a),len(b),round(r['wall_s'],4),flush=True)
        r=read(d/'record.json');check(all(r[k]==t for k,t in common.items()) and {z.name for z in d.iterdir()}=={'record.json','primary.npy','alternate.npy'},'inner evidence')
        x,z=[np.load(c.prior.pin(d/(k+'.npy'),r[k]),allow_pickle=False) for k in ('primary','alternate')];num=r['numerics']
        check(x.shape==z.shape==(len(b),) and np.isfinite(x).all() and np.isfinite(z).all() and np.array_equal(x>0,z>0) and np.max(abs(x-z))==num['max_margin_gap']<1.e-4 and min(abs(x))==num['min_abs_margin']>num['margin_bound'] and num['newton']['gradient']<1.e-7,'teacher solver check')
        q=expit(x);other=np.array([math.exp(min(v,0.))/(1.+math.exp(-abs(v))) for v in x]);err=max(err,float(np.max(abs(q-other))));check(np.isnan(prob[b]).all(),'duplicate target');prob[b]=q;result.append(r)
    check(seen==set(range(len(f))) and np.isfinite(prob).all() and err<1.e-13 and {z.name for z in path.iterdir()}=={str(v['fold']) for v in plan['folds']},'target coverage')
    targets,proof=paired(fit,prob);return targets,dict(protocol=pin,parts=result,probability_error=err,summary=proof)

def soft(t,prob):
    check(t.shape==prob.shape and torch.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all(),'soft label')
    return (1-MIX)*((1-c.SMOOTH)*t.float()+.5*c.SMOOTH)+MIX*prob

def step(m,opt,seq,y,p,j,total):
    ids,mask=c.batchize(seq);t=torch.tensor(y,dtype=torch.long);lr=c.rate(j,total);opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True);pre=c.tensorhash(torch.get_rng_state());a=soft(t,torch.as_tensor(p,dtype=torch.float32));logits=m(ids,mask);loss=F.cross_entropy(logits,torch.stack((1-a,a),dim=1));check(torch.isfinite(loss),'loss');loss.backward();g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();post=c.tensorhash(torch.get_rng_state());check(pre!=post,'stochastic stream')
    return digest([pre,post,j,lr,c.tensorhash(t),c.tensorhash(mask)]),[float(loss.detach()),float(g),lr],c.tensorhash(a)

def target_trace(fit,seed,mode):
    out=[];p=fit['targets'][mode];gold=np.asarray(fit['y'],dtype='i8');a=(1-MIX)*((1-c.SMOOTH)*torch.from_numpy(gold).float()+.5*c.SMOOTH)+MIX*torch.from_numpy(p)
    for e in range(4):
        for batch in c.batches(fit['lens'],0,seed,e):out.append(c.tensorhash(a[batch]))
    return out
