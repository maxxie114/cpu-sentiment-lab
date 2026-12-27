"""Jointly frozen plain-ranking arms, six cached controls. Scoring once, separate scalar audit."""
from collections import Counter
import math,time
import numpy as np
import torch
import ordered as o
from ordered import (c,fc,check,ne,encoded,read,save_new,sha256,checked,CONTROLS,SEEDS,
                     new,slot,AUDIT,FREEZE,PARENT)

MODES=('plain_rank',*CONTROLS)
ARMS=tuple(slot(seed,m) for seed in SEEDS for m in MODES)

def distribution(d):
    # Each root contributes a net of -2,...,+2 across its two paired starts.
    values=d.sum(axis=1);n=len(values);p=np.bincount(values+2,minlength=5)/n
    a=np.polynomial.polynomial.polypow(p,n)
    check(abs(a.sum()-1)<1e-9 and a.min()>=0,'mass');cdf=np.cumsum(a)
    return [(int(np.searchsorted(cdf,q))-2*n)/(2*n) for q in (.025,.975)]


def panel(records,ix,y):
    n=len(ix);truth=ne.binary(y,n);check(len(set(ix))==n and set(records)==set(ARMS),'roster');hits={};averages={};models={}
    for m in MODES:
        correct=[];loss=[]
        for seed in SEEDS:
            key=slot(seed,m);z=records[key];p=ne.binary(z['predictions'],n);v=np.asarray(z['logits'],dtype='f8')
            check(z['arm']==key and z['indices']==c.arrayhash(ix) and z['n']==n and v.shape==(n,2) and np.isfinite(v).all() and np.array_equal(v.argmax(1),p),'prediction')
            cost=np.logaddexp(0,v[np.arange(n),1-truth]-v[np.arange(n),truth]);good=(p==truth).astype('i8');check(int(good.sum())==z['correct'] and abs(cost.mean()-z['cross_entropy'])<1e-6,'accuracy or loss')
            correct.append(good);loss.append(cost);models[key]=dict(correct=int(good.sum()),n=n,ce=float(cost.mean()))
        b=hits[m]=np.stack(correct,axis=1);averages[m]=dict(correct=int(b.sum()),n=2*n,accuracy=float(b.mean()),ce=float(np.mean(loss)))
    contrasts={}
    for m in CONTROLS:
        d=hits['plain_rank']-hits[m];seeds={}
        for j,seed in enumerate(SEEDS):seeds[seed]=dict(fixed=int((d[:,j]>0).sum()),lost=int((d[:,j]<0).sum()))
        contrasts[m]=dict(fixed=int((d>0).sum()),lost=int((d<0).sum()),n=2*n,difference=float(d.mean()),ce_change=averages['plain_rank']['ce']-averages[m]['ce'],seeds=seeds,interval=distribution(d))
    return dict(roots=n,models=models,pooled=averages,contrasts=contrasts,primary='plain_rank_minus_aligned',selection=False,independent=False)


def direct(hist):
    weights=Counter();n=sum(hist.values())
    for key,count in hist.items():weights[key.count('+')-key.count('-')]+=count
    low=min(weights);high=max(weights);a=[1.]
    for _ in range(n):
        z=[0.]*(len(a)+high-low)
        for move,num in weights.items():
            prob=num/n;shift=move-low
            for i,b in enumerate(a):z[i+shift]+=b*prob
        a=z
    check(abs(math.fsum(a)-1)<1e-9,'direct mass');cum=0.;out=[]
    for i,x in enumerate(a):
        cum+=x
        for threshold in (.025,.975):
            if cum-x<threshold<=cum:out.append((i+low*n)/(2*n))
    check(len(out)==2,'interval size');return out


def audit(records,ix,y,report):
    n=len(y);check(set(records)==set(ARMS) and len(set(ix))==len(ix)==n==report['roots'] and all(type(z) is int and z in (0,1) for z in y),'audit rows')
    check(report['primary']=='plain_rank_minus_aligned' and report['selection'] is False and report['independent'] is False,'scope');hit={};loss={};errors=[];patterns={}
    for key in ARMS:
        z=records[key];p=z['predictions'];values=z['logits'];check(z['arm']==key and z['n']==len(p)==len(values)==n and z['indices']==c.arrayhash(ix),'cache')
        check(all(type(t) is int and t in (0,1) for t in p) and all(len(row)==2 and all(type(x) is float and math.isfinite(x) for x in row) for row in values) and p==[int(b>a) for a,b in values],'strict tie')
        hit[key]=[int(a==b) for a,b in zip(p,y)];margins=[row[1-t]-row[t] for row,t in zip(values,y)];loss[key]=math.fsum(max(0,x)+math.log1p(math.exp(-abs(x))) for x in margins)/n
        t=report['models'][key];check(t['n']==n and t['correct']==sum(hit[key])==z['correct'] and abs(z['cross_entropy']-loss[key])<1e-6,'student count');errors.append(abs(t['ce']-loss[key]))
    for mode in MODES:
        w=report['pooled'][mode];cnt=sum(sum(hit[slot(seed,mode)]) for seed in SEEDS);check(w['correct']==cnt and w['n']==n*2 and w['accuracy']==cnt/(2*n),'pooled')
        errors.append(abs(w['ce']-math.fsum(loss[slot(seed,mode)] for seed in SEEDS)/2))
    for m in CONTROLS:
        codes=[];row=report['contrasts'][m];change=[]
        for seed in SEEDS:
            d=[x-z for x,z in zip(hit[new(seed)],hit[slot(seed,m)])];codes.append(d);change.extend(d);check(row['seeds'][seed]==dict(fixed=d.count(1),lost=d.count(-1)),'paired seed')
        patterns[m]=dict(Counter(''.join('-0+'[d+1] for d in pair) for pair in zip(*codes)))
        check(row['interval']==direct(patterns[m]),'paired distribution')
        check(row['n']==2*n and row['fixed']==change.count(1) and row['lost']==change.count(-1) and row['difference']==sum(change)/(2*n),'paired net')
        errors.append(abs(row['ce_change']-math.fsum(loss[new(seed)]-loss[slot(seed,m)] for seed in SEEDS)/2))
    check(max(errors)<1.e-12,'audit cost')
    return dict(roots=n,new_decisions=2*n,cached_decisions=6*n,patterns=patterns,max_ce_error=max(errors))


def reference(a,held,pr):
    d=a.parent/'scores';t=checked(d/'audit.json',AUDIT);rc=checked(d/'receipt.json',t['receipt']);report=checked(d/'report.json',t['report']);mark=checked(d/'marker.json',rc['marker']);fr=checked(a.parent/'freeze.json',FREEZE)
    check(mark['protocol']==t['protocol']==PARENT and mark['freeze']==t['freeze']==FREEZE and rc['report']==t['report'] and not mark['pilot_included'],'baseline')
    ix,(x,y)=held;check(c.arrayhash(ix)==pr['folds']['1']['query_hash']==mark['indices']['1'],'outer order');data={};hashes={}
    for seed in SEEDS:
        for m in CONTROLS:
            k=slot(seed,m);hashes[k]=rc['caches'][k];z=checked(d/(k+'.json'),hashes[k]);q=report['folds']['1']['methods'][m]['seeds'][seed]
            check(z['arm']==k and z['model']==fr['models'][k] and z['marker']==rc['marker'] and z['indices']==mark['indices']['1'] and z['correct']==q['correct'] and q['n']==len(ix) and abs(z['cross_entropy']-q['ce'])<1e-6,'control pin');data[k]=z
    return data,hashes


def evaluate(a):
    o.guard(a);d=a.out/'scores';do=a.stage=='score';check(a.freeze and (a.out/'freeze.json').is_file(),'both endpoints frozen')
    with fc.writer(a.out):
        check(not d.exists() if do else a.stage=='audit' and a.receipt and not (d/'audit.json').exists(),'once only');o.budget(a.out,2)
        tic=time.monotonic();fr=checked(a.out/'freeze.json',a.freeze);ex=checked(a.out/'execution.json',fr['execution']);check(fr==o.freeze(ex) and fr['protocol']==a.pin and fr['assignment']==a.assignment and set(fr['models'])==set(map(new,SEEDS)),'joint seal')
        s,pr,parent,fit,held,saved,old=o.prepare(a,True);o.package(a,s);o.targets(a,pr,fit,saved,old);check(ex==o.run_pair(a,pr,parent,fit),'verified pair')
        data,caches=reference(a,held,pr);ix,(x,y)=held;mark=dict(protocol=a.pin,assignment=a.assignment,freeze=a.freeze,parent_audit=AUDIT,prior_caches=caches,query_hash=c.arrayhash(ix),original_dev_opened=False,original_test_opened=False)
        if do:
            d.mkdir();save_new(d/'marker.json',encoded(mark));mh=sha256(d/'marker.json');files={}
            for seed in SEEDS:
                name=new(seed);v=ex['arms'][name]['terminal'];p=a.out/'students'/name/f"step-{v['step']:04d}"/'state.pt';state=torch.load(c.prior.pin(p,v['payload']),map_location='cpu',mmap=True,weights_only=True)
                check(c.weights(state['model'])==fr['models'][name],'model');m=c.Student(**pr['arch']);m.load_state_dict(state['model'],strict=True)
                raw=ne.predict(m,x,list(range(len(ix))));z=ne.make_record(raw,y,fr['models'][name],name,mh,ix);data[name]=z;file=d/(name+'.json');save_new(file,encoded(z));files[name]=sha256(file);del state,m,raw
            q=panel(data,ix,y);q.update(protocol=a.pin,assignment=a.assignment,freeze=a.freeze,elapsed_s=time.monotonic()-tic);save_new(d/'report.json',encoded(q));save_new(d/'receipt.json',encoded(dict(report=sha256(d/'report.json'),marker=mh,caches=files)));print('receipt',sha256(d/'receipt.json'));return
        rc=checked(d/'receipt.json',a.receipt);check(checked(d/'marker.json',rc['marker'])==mark and set(rc['caches'])==set(map(new,SEEDS)),'control links');q=checked(d/'report.json',rc['report']);check((a.pin,a.assignment,a.freeze)==(q['protocol'],q['assignment'],q['freeze']),'report links')
        for k,key in rc['caches'].items():
            z=checked(d/(k+'.json'),key);check(z['marker']==rc['marker'] and z['model']==fr['models'][k],'fresh links');data[k]=z
        evidence=audit(data,ix,y,q);evidence.update(protocol=a.pin,assignment=a.assignment,freeze=a.freeze,receipt=a.receipt,report=rc['report']);save_new(d/'audit.json',encoded(evidence));print('audit',sha256(d/'audit.json'))

if __name__=='__main__':
    p=o.parser();p.add_argument('stage',choices=('score','audit'));p.add_argument('--freeze',required=True);p.add_argument('--receipt');a=p.parse_args();fc.cpu(2);evaluate(a)
