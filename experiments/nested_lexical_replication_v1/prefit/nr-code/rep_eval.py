"""No pilot or historical predictions. Four-fold paired, stratified analysis after joint freeze."""
import time,math
from collections import Counter
import numpy as np
import torch
import replicate as r
from replicate import check,c,ne,fc,read,save_new,encoded,sha256,ORDER,FOLDS,SEEDS,MODES,DRAWS,RNG

PAIRS=(('aligned','rotated'),('aligned','uniform'),('rotated','uniform'))
KEYS=tuple(a+'_minus_'+b for a,b in PAIRS)

def gate(contrasts,folds):
    rows=[contrasts[key] for key in KEYS[:2]]
    return dict(both_starts=all(t['fixed']>t['lost'] for z in rows for t in z['seeds'].values()),both_net=all(100*(z['fixed']-z['lost'])>=z['n'] for z in rows),both_loss=all(z['ce_change']<=0 for z in rows),fold_consistency=all(sum(v['contrasts'][key]['difference']>0 for v in folds.values())>=3 for key in KEYS[:2]))

def outcome(hits,loss):
    n=hits.shape[0];check(hits.shape==loss.shape==(n,2,3) and n>0 and np.isfinite(loss).all(),'panel');methods={};contrasts={};deltas=[]
    for j,v in enumerate(MODES):
        x=hits[:,:,j];z=loss[:,:,j];methods[v]=dict(correct=int(x.sum()),n=x.size,accuracy=float(x.mean()),ce=float(z.mean()),seeds={str(s):dict(n=n,correct=int(x[:,i].sum()),ce=float(z[:,i].mean())) for i,s in enumerate(SEEDS)})
    for k,(a,b) in zip(KEYS,PAIRS):
        d=hits[:,:,MODES.index(a)]-hits[:,:,MODES.index(b)];deltas.append(d.sum(1));seed={}
        for i,s in enumerate(SEEDS):seed[str(s)]=dict(n=n,fixed=int((d[:,i]>0).sum()),lost=int((d[:,i]<0).sum()),difference=float(d[:,i].mean()))
        contrasts[k]=dict(n=d.size,fixed=int((d>0).sum()),lost=int((d<0).sum()),difference=float(d.mean()),seeds=seed,ce_change=methods[a]['ce']-methods[b]['ce'])
    return dict(roots=n,methods=methods,contrasts=contrasts),np.stack(deltas,axis=1)

def bootstrap(delta,draws):
    rg=np.random.default_rng(RNG);n=sum(len(t) for t in delta);dist=np.zeros((draws,3),dtype='i8')
    for d in delta:
        for i in range(0,draws,100):
            m=min(100,draws-i);ix=rg.integers(len(d),size=(m,len(d)));dist[i:i+m]+=d[ix].sum(1)
    return np.quantile(dist/(2*n),[.025,.975],axis=0).T.tolist()

def compute(records,held,draws=DRAWS):
    check(set(records)==set(ORDER) and set(held)==set(FOLDS),'endpoint roster');all_hits=[];all_loss=[];delta=[];folds={};seen=set()
    for k in FOLDS:
        ix,(_,gold)=held[k];n=len(ix);check(len(set(ix))==n and seen.isdisjoint(ix),'repeated root');seen.update(ix);y=ne.binary(gold,n);hits=np.zeros((n,2,3),dtype='i8');loss=np.zeros((n,2,3))
        for i,s in enumerate(SEEDS):
            for j,v in enumerate(MODES):
                name=f'{k}-{s}-{v}';z=records[name];check(z['arm']==name and z['indices']==c.arrayhash(ix) and z['n']==n,'identity');pred=ne.binary(z['predictions'],n);values=np.asarray(z['logits'],dtype='f8')
                check(values.shape==(n,2) and np.isfinite(values).all() and np.array_equal(values.argmax(1),pred),'argmax');hits[:,i,j]=(pred==y);loss[:,i,j]=np.logaddexp(0.,values[np.arange(n),1-y]-values[np.arange(n),y]);check(int(hits[:,i,j].sum())==z['correct'] and abs(float(loss[:,i,j].mean())-z['cross_entropy'])<1e-6,'cached outcome')
        t,d=outcome(hits,loss);folds[str(k)]=t;delta.append(d);all_hits.append(hits);all_loss.append(loss)
    pooled,_=outcome(np.concatenate(all_hits),np.concatenate(all_loss))
    for key,interval in zip(KEYS,bootstrap(delta,draws)):pooled['contrasts'][key]['interval']=interval
    decision=gate(pooled['contrasts'],folds);return dict(folds=folds,pooled=pooled,gate=decision,replicated=all(decision.values()),primary=KEYS[0],rng=RNG,draws=draws,pilot_included=False)

def audit(records,held,q,draws=DRAWS):
    check(set(records)==set(ORDER) and len(records)==24 and set(held)=={1,2,3,4} and set(q['folds'])=={'1','2','3','4'},'replication inventory');check(q['rng']==20270110 and q['draws']==draws and q['primary']=='aligned_minus_rotated' and q['pilot_included'] is False,'decision plan')
    policy=['aligned','rotated','uniform'];pairs=[('aligned','rotated'),('aligned','uniform'),('rotated','uniform')];signs={-1:'-',0:'0',1:'+'};truth={};bits={};cost={};patterns={};matrices=[];ids=set();ce_errors=[]
    for k in [1,2,3,4]:
        ix,(_,y)=held[k];n=len(ix);check(len(y)==len(set(ix))==n and ids.isdisjoint(ix) and all(type(v) is int and v in (0,1) for v in y),'coverage');ids.update(ix);truth[k]=y
        for s in (601,607):
            for m in policy:
                name=f'{k}-{s}-{m}';v=records[name];p=v['predictions'];a=v['logits'];check(n==v['n']==len(p)==len(a) and all(type(t) is int and t in (0,1) for t in p) and v['indices']==c.arrayhash(ix) and v['arm']==name,'integer response')
                check(all(len(z)==2 and all(type(x) is float and math.isfinite(x) for x in z) for z in a) and p==[int(y1>y0) for y0,y1 in a],'strict tie');hit=[int(u==z) for u,z in zip(p,y)];bits[k,s,m]=hit;diff=[z[1-u]-z[u] for z,u in zip(a,y)];ce=[max(t,0)+math.log1p(math.exp(-abs(t))) for t in diff];cost[k,s,m]=ce;check(sum(hit)==v['correct'] and abs(math.fsum(ce)/n-v['cross_entropy'])<1e-6,'record')
        patt=patterns[str(k)]={};columns=[]
        for u,v in pairs:
            d=[[x-z for x,z in zip(bits[k,s,u],bits[k,s,v])] for s in (601,607)];patt[u+'_minus_'+v]=dict(Counter(signs[x]+signs[z] for x,z in zip(*d)));columns.append([x+z for x,z in zip(*d)])
        matrices.append(np.array(columns,dtype='f8'))
    for which in [1,2,3,4,None]:
        folds=[which] if which else [1,2,3,4];out=q['folds'][str(which)] if which else q['pooled'];n=sum(len(truth[k]) for k in folds);check(out['roots']==n,'root total');averages={}
        for m in policy:
            z=out['methods'][m];total=0;loss=[]
            for s in (601,607):
                x=z['seeds'][str(s)];cnt=sum(sum(bits[k,s,m]) for k in folds);ce=math.fsum(t for k in folds for t in cost[k,s,m])/n;check(x['correct']==cnt and x['n']==n,'seed count');total+=cnt;loss.append(ce);ce_errors.append(abs(ce-x['ce']))
            averages[m]=math.fsum(loss)/2;ce_errors.append(abs(z['ce']-averages[m]));check(total==z['correct'] and z['n']==2*n and z['accuracy']==total/(2*n),'method')
        for u,v in pairs:
            z=out['contrasts'][u+'_minus_'+v];all_d=[]
            for s in (601,607):
                d=[a-b for k in folds for a,b in zip(bits[k,s,u],bits[k,s,v])];all_d.extend(d);check(z['seeds'][str(s)]==dict(n=n,fixed=d.count(1),lost=d.count(-1),difference=sum(d)/n),'per-start changes')
            check(z['n']==2*n and z['fixed']==all_d.count(1) and z['lost']==all_d.count(-1) and z['difference']==sum(all_d)/(2*n),'paired direction');ce_errors.append(abs(averages[u]-averages[v]-z['ce_change']))
    rg=np.random.default_rng(20270110);dist=np.zeros((3,draws));n=len(ids)
    for m in matrices:
        width=m.shape[1]
        for j in range(0,draws,73):
            rows=min(73,draws-j);indices=rg.integers(0,width,size=rows*width).reshape(rows,width)+width*np.arange(rows)[:,None];counts=np.bincount(indices.ravel(),minlength=rows*width).reshape(rows,width);dist[:,j:j+rows]+=m@counts.T
    for i,(u,v) in enumerate(pairs):check(np.allclose(q['pooled']['contrasts'][u+'_minus_'+v]['interval'],np.percentile(dist[i]/(2*n),[2.5,97.5]),rtol=0,atol=1e-14),'draws')
    counts=lambda m,s:sum(sum(bits[k,s,m]) for k in truth);total=lambda m:sum(counts(m,s) for s in (601,607));loss=lambda m:math.fsum(v for k in truth for s in (601,607) for v in cost[k,s,m]);better=lambda m,k:sum(sum(bits[k,s,'aligned'])-sum(bits[k,s,m]) for s in (601,607))>0
    g=dict(both_starts=all(counts('aligned',s)>counts(m,s) for s in (601,607) for m in policy[1:]),both_net=all(total('aligned')-total(m)>=math.ceil(2*n*.01) for m in policy[1:]),both_loss=all(loss('aligned')<=loss(m) for m in policy[1:]),fold_consistency=all(sum(better(m,k) for k in truth)>=3 for m in policy[1:]))
    check(g==q['gate'] and all(g.values()) is q['replicated'] and max(ce_errors)<1e-12,'decision');return dict(roots=n,decisions=6*n,draws=draws,patterns=patterns,max_ce_error=max(ce_errors),gate=g)

def evaluate(a):
    r.location(a);dest=a.out/'scores';do=a.stage=='score';check((a.out/'freeze.json').is_file() and a.freeze,'joint freeze required');check(not dest.exists() if do else a.stage=='audit' and a.receipt and not (dest/'audit.json').exists(),'single pass or audit')
    with fc.writer(a.out):
        start=time.monotonic();cpu=time.process_time();fr=read(c.prior.pin(a.out/'freeze.json',a.freeze));s,fits,held=r.prepare(a);r.package(a,s);check(a.targets==fr['targets'],'target pin');r.target_panel(a,s,fits);ex=r.queue(a,s,fits);check(read(c.prior.pin(a.out/'execution.json',fr['execution']))==ex and fr==r.freeze(a.pin,ex),'joint identity');check(sum(len(t[0]) for t in held.values())==s['queries'],'query inventory')
        mark=dict(protocol=a.pin,freeze=a.freeze,targets=a.targets,indices={str(k):c.arrayhash(q[0]) for k,q in held.items()},original_test_opened=False,original_dev_opened=False,pilot_included=False);data={}
        if do:
            dest.mkdir();save_new(dest/'marker.json',encoded(mark));mh=sha256(dest/'marker.json');cache={}
            for name in ORDER:
                k,seed,m=r.split(name);ix,(x,y)=held[k];record=ex['arms'][name]['terminal'];file=a.out/'arms'/name/f"step-{record['step']:04d}"/'state.pt';z=torch.load(c.prior.pin(file,record['payload']),map_location='cpu',mmap=True,weights_only=True);model=c.Student(**s['arch']);check(c.weights(z['model'])==fr['models'][name],'frozen state');model.load_state_dict(z['model'],strict=True)
                logits=ne.predict(model,x,list(range(len(ix))));v=ne.make_record(logits,y,fr['models'][name],name,mh,ix);file=dest/(name+'.json');save_new(file,encoded(v));cache[name]=sha256(file);data[name]=v;del model,z,logits
            q=compute(data,held);q.update(protocol=a.pin,freeze=a.freeze,targets=a.targets,original_test_opened=False,original_dev_opened=False,scope=s['scope'],wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu);save_new(dest/'report.json',encoded(q));save_new(dest/'receipt.json',encoded(dict(report=sha256(dest/'report.json'),marker=mh,caches=cache)));print('receipt',sha256(dest/'receipt.json'));return
        rc=read(c.prior.pin(dest/'receipt.json',a.receipt));check(set(rc['caches'])==set(ORDER) and read(c.prior.pin(dest/'marker.json',rc['marker']))==mark,'cache identity');q=read(c.prior.pin(dest/'report.json',rc['report']));check(q['protocol']==a.pin and q['freeze']==a.freeze and q['targets']==a.targets and q['scope']==s['scope'] and not q['original_dev_opened'] and not q['original_test_opened'],'scope')
        for name,key in rc['caches'].items():
            v=read(c.prior.pin(dest/(name+'.json'),key));check(v['model']==fr['models'][name] and v['marker']==rc['marker'],'cache binding');data[name]=v
        proof=audit(data,held,q);proof.update(protocol=a.pin,freeze=a.freeze,targets=a.targets,report=rc['report'],receipt=a.receipt);save_new(dest/'audit.json',encoded(proof));print('audit',sha256(dest/'audit.json'))
if __name__=='__main__':
    p=r.parser();p.add_argument('stage',choices=('score','audit'));p.add_argument('--freeze',required=True);p.add_argument('--receipt');a=p.parse_args();fc.cpu(2);evaluate(a)
