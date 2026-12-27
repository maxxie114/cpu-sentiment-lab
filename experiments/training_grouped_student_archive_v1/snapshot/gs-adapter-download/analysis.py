"""Path A. Data from frozen caches only. Root-indexed arrays and paired group draws."""
import math,hashlib
import numpy as np
import contracts as c
from guard import check,digest,tag,names,FOLDS,SEEDS,MODES
PAIRS=((0,1),(0,2),(1,2))
KEYS=('aligned_minus_rotated','aligned_minus_uniform','rotated_minus_uniform')

def panel(hit,loss):
    n=len(hit);check(n>0 and hit.shape==loss.shape==(n,2,3) and np.isfinite(loss).all(),'panel shape');methods={};comparisons={}
    for j,m in enumerate(MODES):
        h=hit[:,:,j];z=loss[:,:,j];methods[m]=dict(correct=int(h.sum()),accuracy=float(h.mean()),ce=float(z.mean()),starts={str(s):dict(correct=int(h[:,i].sum()),ce=float(z[:,i].mean())) for i,s in enumerate(SEEDS)})
    for key,(i,j) in zip(KEYS,PAIRS):
        x=hit[:,:,i]-hit[:,:,j];starts={str(s):dict(fixed=int((x[:,k]>0).sum()),lost=int((x[:,k]<0).sum()),net=int(x[:,k].sum())) for k,s in enumerate(SEEDS)}
        comparisons[key]=dict(fixed=int((x>0).sum()),lost=int((x<0).sum()),net=int(x.sum()),delta=float(x.mean()),ce_change=methods[MODES[i]]['ce']-methods[MODES[j]]['ce'],starts=starts)
    return dict(roots=n,decisions_per_policy=2*n,methods=methods,contrasts=comparisons)

def assemble(records,held,groups,models,marker):
    check(set(records)==set(models)==set(names()) and set(held)==set(FOLDS),'endpoint roster');n=len(groups);hits=np.full((n,2,3),-1,dtype='i8');loss=np.full((n,2,3),np.nan);owner=np.full(n,-1,dtype='i4');blocks={}
    for k in FOLDS:
        ix,_,y=held[k];check(len(ix)==len(y)==len(set(ix))>0 and 0<=min(ix)<=max(ix)<n and all(type(t) is int and t in (0,1) for t in y) and np.all(owner[ix]<0),'query rows');owner[ix]=k;gold=np.asarray(y,dtype='i8')
        for s,seed in enumerate(SEEDS):
            for j,m in enumerate(MODES):
                name=f'{k}-{seed}-{m}';row=records[name];z=np.array(row['logits'],dtype='f8');p=row['predictions']
                check(row['arm']==name and row['indices']==tag(ix) and row['marker']==marker and row['model']==models[name] and row['n']==len(ix),'cache binding')
                check(z.shape==(len(ix),2) and np.isfinite(z).all() and len(p)==len(ix) and all(type(v) is int and v in (0,1) for v in p) and np.array_equal(z.argmax(1),p),'predictions')
                h=(z.argmax(1)==gold).astype('i8');v=np.logaddexp(0.,(1-2*gold)*(z[:,1]-z[:,0]));check(int(h.sum())==row['correct'] and abs(float(v.mean())-row['cross_entropy'])<1e-6,'cache arithmetic')
                hits[ix,s,j]=h;loss[ix,s,j]=v
        blocks[str(k)]=panel(hits[ix],loss[ix])
    check(np.all(hits>=0) and np.all(owner>=0),'missing endpoints');return hits,loss,blocks,owner

def aggregate_groups(hit,groups,owner):
    check(len(groups)==len(hit)==len(owner) and min(groups)==0 and set(groups)==set(range(max(groups)+1)),'component IDs');x=np.asarray(groups,dtype='i8');sizes=np.bincount(x);check(len(sizes)>1 and int((sizes==max(sizes)).sum())==1,'unique largest group')
    a=np.zeros((len(sizes),4),dtype='i8');a[:,0]=sizes
    for i,(left,right) in enumerate(PAIRS,1):np.add.at(a[:,i],x,(hit[:,:,left]-hit[:,:,right]).sum(1))
    for k in FOLDS:
        hist=np.bincount(x[owner==k],minlength=len(sizes));check(np.all((hist==0)|(hist==sizes)),'split cluster')
    return a

def sample(a,draws,seed):
    size=len(a);rg=np.random.default_rng(seed);check(type(rg.bit_generator).__name__=='PCG64','bit generator');out=np.empty((draws,4),dtype='<i8')
    for off in range(0,draws,47):
        n=min(47,draws-off);ix=rg.integers(0,size,size=(n,size),dtype='i8');out[off:off+n]=a[ix].sum(1)
    return out

def grouped(a,draws,seed):
    check(a.ndim==2 and a.shape[1]==4 and min(a[:,0])>0 and len(a)>1 and np.all(np.abs(a[:,1:])<=2*a[:,:1]) and np.all(a[:,2]==a[:,1]+a[:,3]),'group totals');largest=int(a[:,0].argmax());check(int((a[:,0]==a[largest,0]).sum())==1,'largest group')
    d=sample(a,draws,seed);den=d[:,0]*2;lo,hi=(math.ceil(draws*.025)-1,math.ceil(draws*.975)-1);intervals={};omitted={};leave=a.sum(0)-a
    for j,key in enumerate(KEYS,1):
        x=np.sort(d[:,j]/den);intervals[key]=[float(x[lo]),float(x[hi])]
        if j<3:
            z=leave[:,j]/(2*leave[:,0]);omitted[key]=dict(minimum=float(z.min()),maximum=float(z.max()),positive=int((z>0).sum()),zero=int((z==0).sum()),negative=int((z<0).sum()),without_largest_net=int(leave[largest,j]),without_largest_delta=float(z[largest]))
    return dict(groups=len(a),largest=int(a[largest,0]),without_largest_roots=int(leave[largest,0]),draws=draws,seed=seed,root_min=int(d[:,0].min()),root_max=int(d[:,0].max()),root_sum=int(d[:,0].sum()),draw_digest=hashlib.sha256(d.tobytes()).hexdigest(),intervals=intervals,omissions=omitted)

def decision(total,blocks):
    out={}
    for m,key in zip(('rotated','uniform'),KEYS[:2]):
        z=total['contrasts'][key];seeds=[z['starts'][str(s)]['net'] for s in SEEDS];folds=[blocks[str(k)]['contrasts'][key]['net'] for k in FOLDS];check(sum(seeds)==sum(folds)==z['net'],'decision sums')
        out[m]=dict(both_starts=min(seeds)>0,one_point=z['net']*100>=total['decisions_per_policy'],no_worse_loss=z['ce_change']<=0,four_blocks=sum(x>0 for x in folds)>=4)
    return dict(controls=out,passed=all(all(z.values()) for z in out.values()))

def evaluate(records,held,groups,models,marker,draws=20000,seed=20270115):
    h,l,blocks,owner=assemble(records,held,groups,models,marker);total=panel(h,l);a=aggregate_groups(h,groups,owner)
    return dict(blocks=blocks,pooled=total,decision=decision(total,blocks),component=grouped(a,draws,seed),decisions=int(h.size),primary=KEYS[0])
