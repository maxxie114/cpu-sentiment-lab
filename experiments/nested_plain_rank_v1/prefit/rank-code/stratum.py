"""Fit on the exact PR66 inner complements, then reassign PR66 probability values, not labels."""
from collections import defaultdict
import hashlib,math,os,struct,time
import numpy as np
from scipy.special import expit
import replicate as r
from replicate import tr,l,cc,check,read,encoded,save_new,sha256

PREFIX=b'plain-order-v1:'

def grouping(fit):
    n=len(fit['y']);pools=defaultdict(list)
    check(len(fit['roles'])==len(fit['x'])==len(fit['inner'])==len(fit['lens'])==n,'slots')
    for i in range(n):
        v,y=fit['roles'][i],fit['y'][i];f=int(fit['inner'][i]);size=len(fit['x'][i])-2
        check(0<=f<5 and type(v) is bool and y in (0,1) and size>0 and size+2==fit['lens'][i],'key')
        pools[f,v,int(y),size].append(i)
    return pools


def reassignment(fit,values,probs):
    n=len(fit['y']);check(values.shape==probs.shape==(n,) and values.dtype==np.float32 and probs.dtype==np.float64,'precision')
    for a in (values,probs):check(np.isfinite(a).all() and min(a)>=0 and max(a)<=1,'probabilities')
    key=lambda i:hashlib.sha256(PREFIX+np.asarray(fit['x'][i][1:-1],dtype='<i4').tobytes()).digest()
    groups=grouping(fit);idx=np.full(n,-1,dtype='i8');ties=0
    for ids in groups.values():
        receiver=sorted(ids,key=lambda i:(probs[i],key(i),i));donor=sorted(ids,key=lambda i:(values[i],i))
        idx[receiver]=donor;ties+=len(ids)-len({probs[i] for i in ids})
    check(np.array_equal(np.sort(idx),np.arange(n)) and np.array_equal(fit['inner'][idx],fit['inner']),'donor coverage')
    moved=values[idx];verify_assignment(fit,values,probs,moved)
    return moved,dict(groups=len(groups),singletons=sum(len(x)==1 for x in groups.values()),plain_ties=ties,
                      donor_hash=cc.digest(idx),probability_hash=l.bytes_hash(moved,'<f4'))


def verify_assignment(fit,old,plain,new):
    # Rebuild the partition independently. A fixed-width hex string orders all digest bytes.
    slots=defaultdict(list);digests=[]
    for i,row in enumerate(fit['x']):
        fields=(fit['lens'][i],int(fit['y'][i]),int(fit['roles'][i]),int(fit['inner'][i]))
        slots[fields].append(i);code=struct.pack('<'+'i'*(len(row)-2),*row[1:-1]);digests.append(hashlib.sha256(b'plain-order-v1:'+code).hexdigest())
    keys=np.asarray(digests);check(new.shape==old.shape and new.dtype==old.dtype,'mapped layout')
    for bucket in slots.values():
        ids=np.asarray(bucket,dtype='i8');ordered=ids[np.lexsort((ids,keys[ids],plain[ids]))]
        check(np.array_equal(np.sort(old[ids].view('<u4')),np.sort(new[ids].view('<u4'))),'within-cell mass')
        check(np.array_equal(new[ordered],np.sort(old[ids])),'plain order')


def delta(a,b):
    d=np.abs(np.asarray(a,dtype='f8')-np.asarray(b,dtype='f8'))
    return int((d>1e-5).sum()),float(d.mean())

def passes(n,num,avg,reference):
    check(0<=num<=n and n>0 and 0<=avg<=1 and 0<reference<=1,'admission values')
    return bool(4*num>=n and avg>=.1*reference)

def compare(fit,original,primary,alternate,rotation):
    old=original['aligned'];n=len(old);count,base=delta(old,original['rotated'])
    check((count,base)==(rotation['changed'],rotation['mean_abs_change']) and rotation['n']==n and rotation['pass_variation'],'rotation check')
    choices={};probes={}
    for label,prob in [('newton',primary),('alternate',alternate)]:
        mapped,row=reassignment(fit,old,prob);changed,mean=delta(old,mapped)
        row.update(changed=changed,mean_abs_change=mean,pass_displacement=passes(n,changed,mean,base))
        choices[label]=mapped;probes[label]=row
    first,second=choices.values();_,gap=delta(first,second)
    summary=dict(n=n,rotation_changed=count,rotation_mean=base,mean_floor=.1*base,count_floor=(n+3)//4,
                 solutions=probes,different_slots=int(np.count_nonzero(first!=second)),mean_rank_sensitivity=gap,
                 admitted=all(row['pass_displacement'] for row in probes.values()))
    return first,summary


def plain_inner(folder,fit,shape,parent,binding,create):
    if create:folder.mkdir()
    check(folder.is_dir() and cc.digest(fit['inner'])==shape['inner']['assignment'],'group assignment')
    if create:keys,ptr=l.raw([x[1:-1] for x in fit['x']])
    n=len(fit['y']);first=np.full(n,np.nan);other=np.full(n,np.nan);parts=[]
    for j in range(5):
        old=parent['parts'][j];p=shape['inner']['folds'][j];d=folder/str(j)
        ix=np.flatnonzero(fit['inner']!=j);hold=np.flatnonzero(fit['inner']==j)
        check(p==dict(fold=j,fit=len(ix),query=len(hold),fit_hash=cc.digest(ix),query_hash=cc.digest(hold)) and all(old[k]==v for k,v in p.items()),'inner membership')
        check(np.isnan(first[hold]).all() and not np.intersect1d(ix,hold).size and len(ix)+len(hold)==n,'teacher separation')
        fixed=dict(**p,binding=binding,view='plain',width=old['width'],vocab=old['vocab'],unknown=old['unknown'],scale=l.bytes_hash(np.ones(old['width']),'<f8'))
        if create:
            start=time.monotonic();cpu=time.process_time();d.mkdir();v,x,u=l.build(keys,ptr,ix);_,z,miss=l.build(keys,ptr,hold,v);y=np.asarray(fit['y'],dtype='i8')[ix]
            a,b,scale=l.maps(x,z,y,'plain');check(u==0 and cc.digest(v)==old['vocab'] and len(v)==old['width'] and miss==old['unknown'] and fixed['scale']==scale,'feature match')
            a0,b0,num=l.fit(a,b,y);del a,b,x,z
            for label,arr in [('newton',a0),('alternate',b0)]:
                with (d/(label+'.npy')).open('xb') as f:np.save(f,arr,allow_pickle=False);f.flush();os.fsync(f.fileno())
            rec=dict(**fixed,newton=sha256(d/'newton.npy'),alternate=sha256(d/'alternate.npy'),numerics=num,wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,peak_mib=tr.rss_mb())
            save_new(d/'record.json',encoded(rec));print('inner',j,len(ix),len(hold),round(rec['wall_s'],5),flush=True)
        rec=read(d/'record.json');check(all(rec[k]==v for k,v in fixed.items()) and {a.name for a in d.iterdir()}=={'newton.npy','alternate.npy','record.json'},'teacher binding')
        x,z=[np.load(r.c.prior.pin(d/(k+'.npy'),rec[k]),allow_pickle=False) for k in ('newton','alternate')];g=rec['numerics']
        check(x.shape==z.shape==(len(hold),) and x.dtype==z.dtype==np.float64 and np.isfinite(x).all() and np.isfinite(z).all(),'plain values')
        check(np.array_equal(x>0,z>0) and np.max(abs(x-z))==g['max_margin_gap']<1e-4 and min(abs(x))==g['min_abs_margin']>g['margin_bound'] and g['newton']['gradient']<1.e-7 and abs(g['newton']['objective']-g['lbfgs']['objective'])<1e-6,'solver agreement')
        first[hold]=expit(x);other[hold]=expit(z);parts.append(rec)
    check({v.name for v in folder.iterdir()}==set('01234') and np.isfinite(first).all() and np.isfinite(other).all(),'coverage')
    return first,other,parts
