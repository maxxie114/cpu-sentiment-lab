"""Paired analysis and separate audit; no model inference."""
from collections import Counter
import math,statistics
import numpy as np

SEEDS=(557,563)
PARENT='parent'
NEW=tuple(f'{s}-{k}' for s in SEEDS for k in ('plus','minus'))
OLD=tuple(f'{s}-{k}' for s in SEEDS for k in ('true','null'))
ALL=(*NEW,*OLD,PARENT)
COMPARISONS=(('plus','parent'),('minus','parent'),('plus','minus'),('plus','true'),('minus','null'))
RNG=20270104
DRAWS=20000

def check(ok,msg):
    if not ok:raise ValueError(msg)

def key(s,k):return k if k=='parent' else f'{s}-{k}'
def bits(p,n):
    check(type(p) is list and len(p)==n and all(type(i) is int and i in (0,1) for i in p),'binary');return np.array(p,dtype=np.int64)

def decision(primary,diag):
    parent=diag[PARENT]['contrast']['mean_abs_difference'];plus=statistics.mean(diag[key(s,'plus')]['contrast']['mean_abs_difference'] for s in SEEDS)
    tests=dict(both_improve=all(x['delta']>0 for x in primary['pairs']),log_loss=primary['mean_ce_change']<=0,behavior=plus<parent)
    return dict(checks=tests,continue_direction=all(tests.values()))

def scores(keys,y,data,diag,draws=DRAWS):
    n=len(y);check(n==len(keys)==len(set(keys)) and n>0 and set(data)==set(diag)==set(ALL) and type(draws) is int and draws>0,'inventory')
    gold=bits(y,n);hits={};ep={}
    for k,z in data.items():
        a=hits[k]=(bits(z['predictions'],n)==gold).astype(np.int64);c=int(a.sum());ce=z['cross_entropy']
        check(z['n']==n and type(z['correct']) is int and z['correct']==c and type(ce) is float and math.isfinite(ce) and ce>=0,'endpoint')
        ep[k]=dict(n=n,correct=c,accuracy=c/n,cross_entropy=ce)
    out={};matrix=[];order=sorted(range(n),key=keys.__getitem__)
    for l,r in COMPARISONS:
        changes=[];details=[]
        for s in SEEDS:
            u,v=key(s,l),key(s,r);d=hits[u]-hits[v];changes.append(d)
            details.append(dict(seed=s,delta=float(d.mean()),fixed=int((d==1).sum()),lost=int((d==-1).sum()),ce_change=ep[u]['cross_entropy']-ep[v]['cross_entropy']))
        matrix.append(np.sum(changes,axis=0)[order]);ts=[x['delta'] for x in details]
        out[l+'_minus_'+r]=dict(pairs=details,mean=statistics.mean(ts),sd=statistics.stdev(ts),mean_ce_change=statistics.mean(x['ce_change'] for x in details))
    m=np.stack(matrix);rg=np.random.default_rng(RNG);values=np.empty((draws,len(out)))
    for j in range(draws):values[j,:]=m[:,rg.integers(n,size=n)].sum(1)/(2*n)
    for j,item in enumerate(out.values()):item['interval']=np.quantile(values[:,j],[.025,.975]).tolist()
    return dict(n=n,endpoints=ep,contrasts=out,primary='plus_minus_parent',draws=draws,rng=RNG,diagnostic=diag,decision=decision(out['plus_minus_parent'],diag))

def audit(keys,y,entries,report,draws=DRAWS):
    n=len(y);check(len(keys)==len(set(keys))==report['n']==n and n>0 and all(type(v) is int and v in (0,1) for v in y),'labels')
    check(set(entries)==set(report['endpoints'])==set(report['diagnostic'])==set(ALL) and report['draws']==draws and report['rng']==RNG and report['primary']=='plus_minus_parent','design')
    correct={};errors=[]
    for k,v in entries.items():
        p=v['predictions'];check(len(p)==n and all(type(t) is int and t in (0,1) for t in p),'integer predictions');h=correct[k]=[int(i==j) for i,j in zip(p,y)];ce=v['cross_entropy']
        check(v['n']==n and v['correct']==sum(h) and report['endpoints'][k]==dict(correct=sum(h),n=n,accuracy=sum(h)/n,cross_entropy=ce),'counts')
        if k==PARENT:continue
        z=v['logits'];check(len(z)==n and all(len(t)==2 and all(type(i) is float and math.isfinite(i) for i in t) for t in z),'score layout')
        check(p==[int(b>a) for a,b in z],'argmax');x=[t[1-i]-t[i] for t,i in zip(z,y)]
        recomputed=math.fsum(max(a,0)+math.log1p(math.exp(-abs(a))) for a in x)/n
        check(math.isclose(recomputed,ce,rel_tol=1.e-6,abs_tol=1.e-7),'CE');errors.append(abs(recomputed-ce))
    patterns={};ix=sorted(range(n),key=keys.__getitem__);check(set(report['contrasts'])=={l+'_minus_'+r for l,r in COMPARISONS},'contrast set')
    for cmp,c in report['contrasts'].items():
        left,right=cmp.split('_minus_');rows=[];changes=[];loss=[];check(len(c['pairs'])==2,'pairs')
        for seed,v in zip((557,563),c['pairs']):
            a=f'{seed}-{left}';b='parent' if right=='parent' else f'{seed}-{right}';d=[i-j for i,j in zip(correct[a],correct[b])];rows.append(d);changes.append(sum(d)/n);loss.append(entries[a]['cross_entropy']-entries[b]['cross_entropy'])
            check(v==dict(seed=seed,fixed=d.count(1),lost=d.count(-1),delta=changes[-1],ce_change=loss[-1]),'pair')
        check(abs(sum(changes)/2-c['mean'])<=1e-14 and abs(abs(changes[0]-changes[1])/math.sqrt(2)-c['sd'])<=1.e-14 and abs(sum(loss)/2-c['mean_ce_change'])<=1.e-14,'means')
        patterns[cmp]=dict(Counter(''.join({-1:'-',0:'0',1:'+'}[v] for v in p) for p in zip(*rows)))
        net=np.array([rows[0][j]+rows[1][j] for j in ix]);rand=np.random.default_rng(20270104);v=[]
        for j in range(0,draws,125):v.extend(net[rand.integers(n,size=(min(125,draws-j),n))].sum(1)/(2*n))
        check(np.allclose(np.percentile(v,[2.5,97.5]),c['interval'],atol=1e-14,rtol=0),'interval')
    t=report['endpoints'];z=report['diagnostic'];plus=['557-plus','563-plus']
    rules=dict(both_improve=min(t[k]['correct'] for k in plus)>t['parent']['correct'],log_loss=sum(t[k]['cross_entropy'] for k in plus)<=2*t['parent']['cross_entropy'],behavior=sum(z[k]['contrast']['mean_abs_difference'] for k in plus)<2*z['parent']['contrast']['mean_abs_difference'])
    check(report['decision']==dict(checks=rules,continue_direction=all(rules.values())),'direction rule')
    return dict(draws=draws,patterns=patterns,checked=n*9,reused=n*5,new=n*4,recomputed_log_losses=8,max_abs_ce_error=max(errors),prior_ce='Parent loss taken from pinned report; no parent per-sentence logits available.')
