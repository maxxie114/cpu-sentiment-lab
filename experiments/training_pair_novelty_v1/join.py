"""Authenticate existing PR67 rows and reduce them. No training or model library."""
from pathlib import Path
from collections import Counter
import math,os,sys
import numpy as np
import cohorts as co
import aggregates as ag
from anchors import ROOT,MANIFEST,PINS,FOLDS,SEEDS,METHODS,need,near,h,load,pin,name
from aggregates import HALVES,SETS,CONTROLS,SEAL,PLAN


def distributions(folds):
    out={}
    for m in CONTROLS:
        laws={};sizes={}
        for s in HALVES:
            state=np.ones(1);total=0
            for k in FOLDS:
                hist=folds[k]['full'][s]['patterns'][m];n=sum(hist.values());total+=n;weights=np.zeros(5)
                for code,num in hist.items():weights[code.count('+')-code.count('-')+2]+=num/n
                raw=np.polynomial.polynomial.polypow(weights,n)
                state=np.convolve(state,np.pad(raw,(0,4*n+1-len(raw))))
            laws[s]=state;sizes[s]=total
        need(sizes['higher']==sizes['lower'],'equal sample sizes')
        laws['interaction']=np.convolve(laws['higher'],laws['lower'][::-1]);q=out[m]={}
        for label,v in laws.items():
            need(np.all(v>=0) and len(v)%2==1 and abs(v.sum()-1)<1e-9,'polynomial mass')
            q[label]=(np.searchsorted(v.cumsum(),[.025,.975])-(len(v)//2)).tolist()
    return out


def endpoint(row,key,net,y,ix):
    values=np.asarray(row['logits'],dtype='f8');guess=row['predictions'];n=len(y)
    need(row['arm']==key and row['indices']==co.commit(ix) and row['marker']==net['rc']['marker'] and row['model']==net['fr']['models'][key],'endpoint link')
    need(row['n']==n==len(guess) and values.shape==(n,2) and all(type(k) is int and k in (0,1) for k in guess) and np.isfinite(values).all(),'decision format')
    need(np.array_equal(values.argmax(1),guess),'prediction tie or sign')
    hits=(np.asarray(guess)==y).astype('i8');cost=np.logaddexp(0.,values[np.arange(n),1-y]-values[np.arange(n),y]);need(int(hits.sum())==row['correct'] and abs(cost.mean()-row['cross_entropy'])<1e-6,'original count and loss')
    return hits,cost


def cell(records,k,indices):
    m=len(indices);out=dict(roots=m,methods={},patterns={});binary={}
    for method in METHODS:
        cols=[];z=out['methods'][method]={}
        for seed in SEEDS:
            key=name(k,seed,method);good,cost=records[key];cols.append(good[indices]);z[seed]=dict(correct=int(cols[-1].sum()),cost=float(cost[indices].sum()))
        binary[method]=np.stack(cols,axis=1)
    for ctrl in CONTROLS:
        difference=binary['aligned']-binary[ctrl]
        out['patterns'][ctrl]=dict(Counter(''.join('-0+'[int(v+1)] for v in row) for row in difference))
    return out


def scalar_replay(k,y,raw,bins,rows):
    # Build hard decisions and signed losses directly from pairs of scalar logits.
    good={};costs={};errors=[]
    for method in METHODS:
        for seed in SEEDS:
            key=name(k,seed,method);z=raw[key];bits=[];loss=[]
            for i,(t,p,values) in enumerate(zip(y,z['predictions'],z['logits'])):
                need(type(p) is int and p==int(values[1]>values[0]) and all(type(v) is float and math.isfinite(v) for v in values),'scalar logits')
                bits.append(p==int(t));v=values[1-int(t)]-values[int(t)];loss.append(max(v,0.)+math.log1p(math.exp(-abs(v))))
            good[method,seed]=bits;costs[method,seed]=loss
    for scope in SETS:
        for side in HALVES:
            sub=bins[scope][side];r=rows[scope][side];need(len(sub)==r['roots'],'subgroup')
            for (method,seed),bits in good.items():
                src=r['methods'][method][seed];need(src['correct']==sum(bits[j] for j in sub),'scalar correct')
                errors.append(abs(math.fsum(costs[method,seed][j] for j in sub)-src['cost'])/len(sub))
            for ctrl in CONTROLS:
                counts=Counter()
                for i in sub:
                    code=''
                    for seed in SEEDS:
                        left=good['aligned',seed][i];right=good[ctrl,seed][i];code+='0' if left==right else '+' if left else '-'
                    counts[code]+=1
                need(r['patterns'][ctrl]==counts,'scalar switches')
    return max(errors)


def run(a):
    co.guard(a);sealed=load(a.membership,SEAL);cov,private,net=co.census(a);need(cov==sealed and co.PLAN==PLAN,'outcome-blind grouping');ag.memberships(cov)
    # No label indexing or row-level student files until matching the independent cohort seal.
    mf=load(a.cache/'manifest.json',MANIFEST);d=a.cache/'base';gold_hash=load(d/'record.json',mf['base'])['arrays']['gold']
    gold=np.load(pin(d/'gold.npy',gold_hash),mmap_mode='r',allow_pickle=False);need(len(gold)==66215,'training source')
    seen=set();folds={};errors=[];n=0
    for k in FOLDS:
        ix,origin,bins=private[k];y=np.asarray(gold[origin],dtype='i8');need(set(y.tolist())=={0,1} and len(ix)==len(y),'training gold');n+=len(ix)
        raw={};data={}
        for seed in SEEDS:
            for method in METHODS:
                key=name(k,seed,method);tag=net['rc']['caches'][key];need(tag not in seen,'repeated cache');seen.add(tag)
                row=load(a.scores/(key+'.json'),tag);raw[key]=row;data[key]=endpoint(row,key,net,y,ix)
        folds[k]={scope:{side:cell(data,k,bins[scope][side]) for side in HALVES} for scope in SETS}
        errors.append(scalar_replay(k,y,raw,bins,folds[k]))
    need(n==4872 and len(seen)==24 and max(errors)<1.e-12,'scalar audit')
    result=dict(name='ordered_pair_novelty_v1',plan=PLAN,membership=SEAL,parent=PINS['students']['audit'],new_predictions=0,new_fits=0,
                audit=dict(roots=n,endpoints=len(seen),decisions=n*6,max_mean_loss_error=max(errors)),folds=folds,bounds=distributions(folds),
                sources={f:h(ROOT/f) for f in ('anchors.py','aggregates.py','cohorts.py','join.py','test_census.py','test_operator.py')})
    ag.verify(cov,result,net);co.write(a.output,result)
    print('Rebuilt both sealed partitions; 24 distinct PR67 caches, 29,232 decisions. No new fitting or inference.')
    print('Largest conditional mean log-loss error',max(errors));print('Aggregate',h(a.output))

if __name__=='__main__':
    p=co.parser();p.add_argument('--membership',type=Path,required=True);p.add_argument('--scores',type=Path,required=True);run(p.parse_args())
