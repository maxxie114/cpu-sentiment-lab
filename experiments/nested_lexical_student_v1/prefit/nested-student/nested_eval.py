"""Adapted from PR58 for nested targets: locked one-fold scorer; historical uniform models are read as records, never executed."""
from collections import Counter
import math,time
import numpy as np
import torch
import nested as f
from nested import ne,fc,c,check,read,encoded,sha256,save_new,SEEDS,ORDER,DRAW,RNG

ROLES=('aligned','rotated','uniform');PAIRS=(('aligned','rotated'),('aligned','uniform'),('rotated','uniform'))

def identifier(s,t):return f'{s}-{t}'

def historical(path,s):
    data={}
    for seed in SEEDS:
        z=s['controls'][str(seed)];r=read(c.prior.pin(path/(z['name']+'.json'),z['cache']));check(r['arm']==z['name']==f.oldname(seed) and r['model']==z['model'] and r['marker']==s['parent']['marker'],'cached control');data[identifier(seed,'uniform')]=r
    return data

def resample(changes,draws):
    rng=np.random.default_rng(RNG);n=changes.shape[1];v=np.empty((draws,len(changes)),dtype='i8')
    for i in range(0,draws,125):
        m=min(draws-i,125);ix=rng.integers(n,size=(m,n));v[i:i+m]=changes[:,ix].sum(axis=2).T
    return np.quantile(v/(2*n),[.025,.975],axis=0).T.tolist()

def gate(contrasts):
    two=[contrasts['aligned_minus_'+v] for v in ('rotated','uniform')]
    return dict(strict_both_starts=all(r['fixed']>r['lost'] for t in two for r in t['seeds'].values()),
        net_both=all(100*(t['fixed']-t['lost'])>=t['n'] for t in two),log_loss_both=all(t['ce_change']<=0 for t in two))

def compute(data,query,y,draws=DRAW):
    n=len(y);target=ne.binary(y,n);check(len(set(query))==len(query)==n and set(data)=={identifier(s,t) for s in SEEDS for t in ROLES},'decision panel');results={};pooled={};hit={};loss={}
    for name,r in data.items():
        seed,t=name.split('-');check(r['arm']==(f.oldname(seed) if t=='uniform' else name) and r['n']==n and r['indices']==c.arrayhash(query),'query order');pred=ne.binary(r['predictions'],n);a=hit[name]=(pred==target).astype('i8');z=np.asarray(r['logits'],dtype='f8')
        check(z.shape==(n,2) and np.isfinite(z).all() and np.array_equal(z.argmax(axis=1),pred) and int(a.sum())==r['correct'],'hard decision');probs=z[np.arange(n),1-target]-z[np.arange(n),target];ce=float(np.logaddexp(0.,probs).mean());check(abs(ce-r['cross_entropy'])<1e-6,'loss disagreement');loss[name]=ce
        results[name]=dict(n=n,correct=int(a.sum()),accuracy=float(a.mean()),ce=ce)
    for t in ROLES:
        total=sum(results[identifier(s,t)]['correct'] for s in SEEDS);pooled[t]=dict(n=2*n,correct=total,accuracy=total/(2*n),ce=math.fsum(loss[identifier(s,t)] for s in SEEDS)/2)
    deltas=[];contrasts={}
    for a,b in PAIRS:
        d=np.stack([hit[identifier(s,a)]-hit[identifier(s,b)] for s in SEEDS]);deltas.append(d.sum(0));stats={}
        for seed,z in zip(SEEDS,d):stats[str(seed)]=dict(fixed=int((z==1).sum()),lost=int((z==-1).sum()),difference=float(z.mean()))
        contrasts[a+'_minus_'+b]=dict(n=2*n,seeds=stats,fixed=int((d>0).sum()),lost=int((d<0).sum()),difference=float(d.mean()),ce_change=pooled[a]['ce']-pooled[b]['ce'])
    for t,bounds in zip(contrasts.values(),resample(np.stack(deltas),draws)):t['interval']=bounds
    g=gate(contrasts);return dict(primary='aligned_minus_rotated',roots=n,models=results,pooled=pooled,contrasts=contrasts,draws=draws,rng=RNG,gate=g,consider_replication=all(g.values()))

def audit(data,query,y,report,draws=DRAW):
    n=len(y);check(len(set(query))==len(query)==n==report['roots'] and all(type(v) is int and v in (0,1) for v in y),'audit panel');check(set(data)==set(report['models'])=={identifier(s,t) for s in (601,607) for t in ('aligned','rotated','uniform')},'six endpoints')
    check(report['draws']==draws and report['rng']==20270109 and report['primary']=='aligned_minus_rotated' and set(report['contrasts'])=={a+'_minus_'+b for a,b in PAIRS},'analysis definition')
    errors=[];hits={};loss={};totals={};agg={}
    for name,r in data.items():
        v=r['logits'];z=r['predictions'];check(len(v)==len(z)==r['n']==n and r['indices']==c.arrayhash(query) and all(type(x) is int and x in (0,1) for x in z),'cache order')
        check(all(len(t)==2 and all(type(x) is float and math.isfinite(x) for x in t) for t in v) and z==[int(x[1]>x[0]) for x in v],'cached argmax')
        bits=hits[name]=[int(q==t) for q,t in zip(z,y)];diff=[q[1-j]-q[j] for q,j in zip(v,y)];avg=loss[name]=math.fsum(max(0.,t)+math.log1p(math.exp(-abs(t))) for t in diff)/n;obs=report['models'][name]
        check(sum(bits)==obs['correct']==r['correct'] and obs['n']==n and obs['accuracy']==sum(bits)/n and abs(obs['ce']-avg)<1e-12 and abs(avg-r['cross_entropy'])<1e-6,'model total');errors.append(abs(obs['ce']-avg))
    for policy in ROLES:
        names=[f'{s}-{policy}' for s in (601,607)];a=report['pooled'][policy];u=totals[policy]=sum(sum(hits[name]) for name in names);ce=agg[policy]=math.fsum(loss[name] for name in names)/2;check(a['n']==2*n and a['correct']==u and a['accuracy']==u/(2*n) and abs(a['ce']-ce)<1e-12,'pooled')
    patterns={}
    for left,right in PAIRS:
        contrast=left+'_minus_'+right;row=report['contrasts'][contrast];rows=[]
        for s in ['601','607']:
            t=[i-j for i,j in zip(hits[s+'-'+left],hits[s+'-'+right])];rows.append(t);check(row['seeds'][s]==dict(fixed=t.count(1),lost=t.count(-1),difference=sum(t)/n),'seed delta')
        both=rows[0]+rows[1];check(row['n']==2*n and row['fixed']==both.count(1) and row['lost']==both.count(-1) and row['difference']==sum(both)/(2*n) and abs(row['ce_change']-(agg[left]-agg[right]))<1e-12,'contrast')
        patterns[contrast]=dict(Counter(''.join({1:'+',0:'0',-1:'-'}[x] for x in u) for u in zip(*rows)))
        # Independent stream, flattened batches of 73 rather than the scorer's 125 by 3-D indexing.
        generator=np.random.default_rng(20270109);ch=np.array([u+v for u,v in zip(*rows)]);net=[]
        for j in range(0,draws,73):
            m=min(73,draws-j);ix=generator.integers(0,n,m*n);net.extend(np.take(ch,ix).reshape(m,n).sum(1).tolist())
        check(np.allclose(np.percentile(np.asarray(net)/(2*n),[2.5,97.5]),row['interval'],rtol=0,atol=1e-14),'bootstrap')
    g=dict(strict_both_starts=all(sum(hits[f'{s}-aligned'])>sum(hits[f'{s}-{t}']) for s in (601,607) for t in ('rotated','uniform')),
           net_both=totals['aligned']-max(totals['rotated'],totals['uniform'])>=math.ceil(2*n*.01),log_loss_both=agg['aligned']<=min(agg['uniform'],agg['rotated']))
    check(report['gate']==g and report['consider_replication'] is all(g.values()),'decision gate')
    return dict(roots=n,decisions=6*n,new_decisions=4*n,cached_decisions=2*n,draws=draws,patterns=patterns,max_abs_ce_error=max(errors),verified_gate=g)

def evaluate(a):
    f.location(a);dest=a.out/'scores';do=a.stage=='score';check(a.freeze and (a.out/'freeze.json').is_file(),'freeze required')
    if do:check(not dest.exists(),'one pass only')
    else:check(a.stage=='audit' and a.receipt and not (dest/'audit.json').exists(),'audit status')
    with fc.writer(a.out):
        t=time.monotonic();cpu=time.process_time();fr=read(c.prior.pin(a.out/'freeze.json',a.freeze));s,fit,(query,(inputs,y))=f.prepare(a);f.package(a,s);check(a.targets and a.targets==fr['targets'],'target binding');f.targets(a,s,fit,False)
        ex=f.queue(a,s,fit);check(read(c.prior.pin(a.out/'execution.json',fr['execution']))==ex and f.freeze(a.pin,ex)==fr,'freeze drift')
        marker=dict(protocol=a.pin,freeze=a.freeze,query_indices=c.arrayhash(query),prior_caches={k:v['cache'] for k,v in s['controls'].items()},original_dev_opened=False,original_test_opened=False)
        data=historical(a.controls,s)
        if do:
            dest.mkdir();save_new(dest/'marker.json',encoded(marker));mh=sha256(dest/'marker.json');caches={}
            for name in ORDER:
                r=ex['arms'][name]['records'][-1];model=c.Student(**s['arch']);p=a.out/'arms'/name/f"step-{r['step']:04d}"/'state.pt';v=torch.load(c.prior.pin(p,r['payload']),map_location='cpu',weights_only=True,mmap=True)
                check(c.weights(v['model'])==fr['models'][name],'endpoint identity');model.load_state_dict(v['model'],strict=True);logits=ne.predict(model,inputs,list(range(len(query))));record=ne.make_record(logits,y,fr['models'][name],name,mh,query)
                file=dest/(name+'.json');save_new(file,encoded(record));caches[name]=sha256(file);data[name]=record;del model,v,logits
            report=compute(data,query,y);report.update(protocol=a.pin,freeze=a.freeze,original_test_opened=False,original_dev_opened=False,scope=s['scope'],elapsed_s=time.monotonic()-t,cpu_s=time.process_time()-cpu)
            save_new(dest/'report.json',encoded(report));save_new(dest/'receipt.json',encoded(dict(report=sha256(dest/'report.json'),marker=mh,caches=caches)));print('receipt',sha256(dest/'receipt.json'));return
        rc=read(c.prior.pin(dest/'receipt.json',a.receipt));check(read(c.prior.pin(dest/'marker.json',rc['marker']))==marker and set(rc['caches'])==set(ORDER),'receipt or label layout');report=read(c.prior.pin(dest/'report.json',rc['report']))
        check(report['protocol']==a.pin and report['freeze']==a.freeze and report['scope']==s['scope'] and not report['original_dev_opened'] and not report['original_test_opened'],'report')
        for name,h in rc['caches'].items():
            row=read(c.prior.pin(dest/(name+'.json'),h));check(row['arm']==name and row['model']==fr['models'][name] and row['marker']==rc['marker'],'new cache');data[name]=row
        proof=audit(data,query,y,report);proof.update(protocol=a.pin,freeze=a.freeze,report=rc['report'],receipt=a.receipt);save_new(dest/'audit.json',encoded(proof));print('audit',sha256(dest/'audit.json'))

if __name__=='__main__':
    p=f.parser();p.add_argument('stage',choices=('score','audit'));p.add_argument('--freeze',required=True);p.add_argument('--controls',required=True,type=f.Path);p.add_argument('--receipt');a=p.parse_args();fc.cpu(2);evaluate(a)
