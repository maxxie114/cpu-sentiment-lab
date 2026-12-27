"""One final pass over omitted training roots ONLY, after all twenty arms freeze."""
from collections import Counter
import math,statistics,time
import numpy as np
import torch
from torch.nn import functional as F
import net_study as st
from net_study import c,fc,sha256,digest,encoded,read,check,save_new

N=6047;DRAWS=20000;SEEDS=(601,607);POLICIES=('matched_block','placebo')

def binary(v,n):
    check(type(v) is list and len(v)==n and all(type(i) is int and i in (0,1) for i in v),'integer binary');return np.asarray(v,dtype='i8')

def rowname(k,s,v):return f'{k}-{s}-{v}'

def make_record(z,y,ident,arm,marker,ix):
    n=len(y);target=binary(y,n);check(z.dtype==torch.float32 and z.shape==(n,2) and torch.isfinite(z).all(),'invalid response');p=z.argmax(1).tolist();count=int((np.array(p)==target).sum())
    return dict(arm=arm,indices=c.arrayhash(ix),marker=marker,model=ident,n=n,correct=count,cross_entropy=float(F.cross_entropy(z,torch.tensor(y))),predictions=p,logits=z.tolist())

@torch.inference_mode()
def predict(model,x,ix):
    model.eval();out=[]
    for j in range(0,len(ix),128):
        ids,mask=c.batchize([x[i] for i in ix[j:j+128]]);out.append(model(ids,mask))
    return torch.cat(out)

def sampling(deltas,draws):
    rng=np.random.default_rng(st.EVAL_SEED);n=sum(d.shape[1] for d in deltas);z=np.zeros(draws,dtype='i8')
    for d in deltas:
        t=d.sum(0);m=len(t)
        for i in range(0,draws,100):
            ix=rng.integers(m,size=(min(100,draws-i),m));z[i:i+len(ix)]+=t[ix].sum(1)
    return np.quantile(z/(2*n),[.025,.975]).tolist()

def compute(parts,y,records,draws=DRAWS):
    n=len(y);gold=binary(y,n);check(len(parts)==5 and sorted(i for p in parts for i in p['query'])==list(range(n)) and set(records)==set(c.NAMES),'coverage')
    summary={};out=[];ds=[];pooled={}
    for k,t in enumerate(parts):
        ix=t['query'];b=len(ix);check(len(ix)>0,'empty fold');v=[]
        for s in SEEDS:
            hits={}
            for policy in POLICIES:
                arm=rowname(k,s,policy);row=records[arm];p=binary(row['predictions'],b);a=hits[policy]=(p==gold[ix]).astype('i8');count=int(a.sum());ce=row['cross_entropy']
                check(row['arm']==arm and row['indices']==c.arrayhash(ix) and row['n']==b and type(row['correct']) is int and row['correct']==count and type(ce) is float and 0<=ce<math.inf,'record')
                summary[arm]=dict(n=b,correct=count,accuracy=count/b,cross_entropy=ce)
            v.append(hits['placebo']-hits['matched_block'])
        d=np.stack(v);ds.append(d);out.append(dict(fold=k,n=b,fixed=int((d==1).sum()),lost=int((d==-1).sum()),difference=float(d.mean())))
    combined=np.concatenate(ds,axis=1);by_seed=[]
    for j,s in enumerate(SEEDS):
        v=combined[j];by_seed.append(dict(seed=s,fixed=int((v==1).sum()),lost=int((v==-1).sum()),difference=float(v.mean())))
    for policy in POLICIES:
        rows=[summary[rowname(k,s,policy)] for s in SEEDS for k in range(5)];a=sum(m['correct'] for m in rows);pooled[policy]=dict(correct=a,n=2*n,accuracy=a/(2*n),cross_entropy=math.fsum(m['cross_entropy']*m['n'] for m in rows)/(2*n))
    return dict(primary='placebo_minus_matched_block',rows=n,draws=draws,rng=st.EVAL_SEED,models=summary,by_fold=out,by_seed=by_seed,pooled=pooled,
                mean=float(combined.mean()),mean_ce_change=pooled['placebo']['cross_entropy']-pooled['matched_block']['cross_entropy'],sd=statistics.stdev(v['difference'] for v in by_seed),interval=sampling(ds,draws))


def audit(parts,y,records,report,draws=DRAWS):
    n=len(y);check(sorted(i for q in parts for i in q['query'])==list(range(n)) and len(parts)==5 and all(type(x) is int and x in (0,1) for x in y),'label coverage')
    check(set(records)==set(report['models'])==set(c.NAMES) and report['rows']==n and report['primary']=='placebo_minus_matched_block' and report['draws']==draws and report['rng']==20270105,'scope')
    hits={};errors=[];loss={};all_changes=[[],[]];patterns=[];rng=np.random.default_rng(20270105);boot=np.zeros(draws,dtype=np.int64)
    for name,r in records.items():
        fold,s,policy=c.split(name);ix=parts[fold]['query'];b=len(ix);truth=[y[j] for j in ix];p=r['predictions'];v=r['logits']
        check(len(v)==len(p)==b and r['indices']==c.arrayhash(ix) and r['arm']==name and all(type(j) is int and j in (0,1) for j in p),'prediction layout')
        check(all(len(z)==2 and all(type(j) is float and math.isfinite(j) for j in z) for z in v) and p==[int(q>t) for t,q in v],'float argmax')
        score=[t[1-j]-t[j] for t,j in zip(v,truth)];ce=math.fsum(max(x,0.)+math.log1p(math.exp(-abs(x))) for x in score)/b
        check(math.isclose(ce,r['cross_entropy'],rel_tol=1.e-6,abs_tol=1.e-7),'cross entropy');errors.append(abs(ce-r['cross_entropy']));loss[name]=ce*b
        a=hits[name]=[int(u==j) for u,j in zip(p,truth)];check(r['n']==b and r['correct']==sum(a) and report['models'][name]==dict(n=b,correct=sum(a),accuracy=sum(a)/b,cross_entropy=r['cross_entropy']),'correctness')
    for k,t in enumerate(parts):
        b=len(t['query']);rows=[]
        for i,s in enumerate((601,607)):
            d=[u-v for u,v in zip(hits[f'{k}-{s}-placebo'],hits[f'{k}-{s}-matched_block'])];rows.append(d);all_changes[i].extend(d)
        net=[u+v for u,v in zip(*rows)];both=rows[0]+rows[1];check(report['by_fold'][k]==dict(fold=k,n=b,fixed=both.count(1),lost=both.count(-1),difference=sum(net)/(2*b)),'fold counts')
        patterns.append(dict(Counter(''.join({1:'+',0:'0',-1:'-'}[x] for x in vals) for vals in zip(*rows))))
        z=np.asarray(net)
        for i in range(0,draws,73):
            m=min(draws-i,73);boot[i:i+m]+=z[rng.integers(0,b,size=m*b)].reshape(m,b).sum(1)
    means=[]
    for j,s in enumerate((601,607)):
        d=all_changes[j];means.append(sum(d)/n);check(report['by_seed'][j]==dict(seed=s,fixed=d.count(1),lost=d.count(-1),difference=means[-1]),'seed totals')
    check(abs(sum(means)*.5-report['mean'])<1e-14 and abs(abs(means[0]-means[1])/math.sqrt(2)-report['sd'])<1e-14,'effect')
    check(np.allclose(report['interval'],np.percentile(boot/(2*n),[2.5,97.5]),atol=1e-14,rtol=0),'paired bootstrap')
    for pol in POLICIES:
        v=report['pooled'][pol];correct=sum(sum(x) for name,x in hits.items() if name.endswith(pol));ce=sum(x for name,x in loss.items() if name.endswith(pol))/(2*n)
        check(v['n']==2*n and v['correct']==correct and v['accuracy']==correct/(2*n) and abs(v['cross_entropy']-ce)<1e-6,'pooled counts')
    check(abs(report['pooled']['placebo']['cross_entropy']-report['pooled']['matched_block']['cross_entropy']-report['mean_ce_change'])<1.e-14,'CE difference')
    return dict(decisions=4*n,roots=n,strict_argmax=True,patterns=patterns,draws=draws,max_ce_error=max(errors),seed_order=[601,607])


def evaluate(a):
    st.location(a);check(a.freeze and (a.out/'freeze.json').is_file(),'joint freeze required');dest=a.out/'scores';do=a.stage=='score'
    if do:check(not dest.exists(),'scoring already opened')
    else:check(a.stage=='audit' and a.receipt and not (dest/'audit.json').exists(),'audit or receipt')
    with fc.writer(a.out):
        start=time.monotonic();proc=time.process_time();f=read(c.prior.pin(a.out/'freeze.json',a.freeze));sp,ctx=st.prepare(a);st.package(a,sp);check(st.queue(a,sp,ctx)==f,'freeze mismatch')
        parts,x,y=ctx;marker=dict(protocol=a.pin,freeze=a.freeze,folds=[z['proof']['query_indices'] for z in parts],unit='training roots only',original_test_opened=False,original_dev_opened=False)
        data={}
        if do:
            dest.mkdir();save_new(dest/'marker.json',encoded(marker));mh=sha256(dest/'marker.json');hashes={}
            for name in c.NAMES:
                k,s,_=c.split(name);ix=parts[k]['query'];d=a.out/'arms'/name;last=f['arms'][name];folder=d/f"step-{last['steps']:04d}";row=read(c.prior.pin(folder/'record.json',last['history']));file=c.prior.pin(folder/'state.pt',row['payload'])
                z=torch.load(file,map_location='cpu',mmap=True,weights_only=True);check(c.weights(z['model'])==last['model'],'model digest');model=c.Student(**c.ARCH);model.load_state_dict(z['model'],strict=True)
                logits=predict(model,x,ix);v=make_record(logits,[y[i] for i in ix],last['model'],name,mh,ix);file=dest/(name+'.json');save_new(file,encoded(v));hashes[name]=c.prior.h(file);data[name]=v;del model,z,logits
            report=compute(parts,y,data);report.update(protocol=a.pin,freeze=a.freeze,original_test_opened=False,original_dev_opened=False,scope=sp['scope'],wall_s=time.monotonic()-start,cpu_s=time.process_time()-proc)
            save_new(dest/'report.json',encoded(report));save_new(dest/'receipt.json',encoded(dict(report=sha256(dest/'report.json'),marker=mh,caches=hashes)));print('receipt',sha256(dest/'receipt.json'));return
        rc=read(c.prior.pin(dest/'receipt.json',a.receipt));report=read(c.prior.pin(dest/'report.json',rc['report']));check(read(c.prior.pin(dest/'marker.json',rc['marker']))==marker and set(rc['caches'])==set(c.NAMES),'identity')
        check(report['protocol']==a.pin and report['freeze']==a.freeze and not report['original_test_opened'] and not report['original_dev_opened'],'report')
        for name,h in rc['caches'].items():
            row=read(c.prior.pin(dest/(name+'.json'),h));check(row['model']==f['arms'][name]['model'] and row['marker']==rc['marker'],'cache metadata');data[name]=row
        out=audit(parts,y,data,report);out.update(protocol=a.pin,freeze=a.freeze,report=rc['report'],receipt=a.receipt);save_new(dest/'audit.json',encoded(out));print('audit',sha256(dest/'audit.json'))

if __name__=='__main__':
    p=st.parser();p.add_argument('stage',choices=('score','audit'));p.add_argument('--freeze',required=True);p.add_argument('--receipt');a=p.parse_args();fc.cpu(2);evaluate(a)
