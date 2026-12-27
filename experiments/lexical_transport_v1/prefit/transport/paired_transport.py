"""All accuracy differences are oriented treatment minus reference, sharing sentence draws."""
from collections import Counter
import statistics,math
import numpy as np
from frozen_cache import check
BASES=('old-l2sp-461','broad-l2sp-461','old-l2sp-467','broad-l2sp-467')
MODES=('base','leading','full')
NEW=tuple(b+'-'+m for b in BASES for m in MODES[1:])
ALL=tuple(b+'-'+m for b in BASES for m in MODES)
CONTRASTS=(('full','base'),('full','leading'),('leading','base'))
RNG=20270102
DRAWS=20000

def binary(a,n):
    check(type(a) is list and len(a)==n and all(type(x) is int and x in (0,1) for x in a),'binary values');return np.array(a)

def effects(keys,y,records,draws=DRAWS):
    n=len(keys);check(n==len(set(keys)) and n>0 and all(type(k) is str and k for k in keys) and set(records)==set(ALL) and type(draws) is int and draws>0,'inventory')
    labels=binary(y,n);hits={};ends={}
    for k,entry in records.items():
        h=hits[k]=(binary(entry['predictions'],n)==labels).astype('i8');correct=int(h.sum());loss=entry['cross_entropy']
        check(type(entry['correct']) is int and entry['correct']==correct and entry['n']==n and type(loss) is float and math.isfinite(loss) and loss>=0,'metrics')
        ends[k]=dict(n=n,correct=correct,accuracy=correct/n,cross_entropy=loss)
    contrast={};d=[];ix=sorted(range(n),key=keys.__getitem__)
    for a,b in CONTRASTS:
        pairs=[];dd=[]
        for prefix in BASES:
            x,z=prefix+'-'+a,prefix+'-'+b;delta=hits[x]-hits[z];dd.append(delta)
            pairs.append(dict(parent=prefix,fixed=int((delta==1).sum()),lost=int((delta==-1).sum()),difference=float(delta.mean()),ce_change=ends[x]['cross_entropy']-ends[z]['cross_entropy']))
        ds=[q['difference'] for q in pairs];contrast[a+'_minus_'+b]=dict(pairs=pairs,mean=statistics.mean(ds),sample_sd=statistics.stdev(ds),mean_ce_change=statistics.mean(q['ce_change'] for q in pairs))
        d.append(np.sum(dd,axis=0)[ix])
    rng=np.random.default_rng(RNG);boot=np.empty((draws,3));d=np.array(d)
    for j in range(draws):boot[j]=d[:,rng.integers(n,size=n)].sum(1)/(4*n)
    for i,name in enumerate(contrast):contrast[name]['interval']=np.quantile(boot[:,i],[.025,.975]).tolist()
    return dict(primary='full_minus_base',draws=draws,rng=RNG,n=n,contrasts=contrast,endpoints=ends,original_test_opened=False,
                scope='Repeatedly reused SST dev; four correlated continuations of seed201, not independent evidence.',nominee='unchanged seed201')


def arithmetic(keys,y,rows,report,draws=DRAWS):
    n=len(y);check(len(set(keys))==len(keys)==n==report['n'] and n>0 and set(rows)==set(ALL)==set(report['endpoints']),'audit identity')
    check(report['rng']==RNG and report['draws']==draws and report['primary']=='full_minus_base' and not report['original_test_opened'],'audit design')
    check(set(report['contrasts'])=={a+'_minus_'+b for a,b in CONTRASTS},'contrasts')
    check(all(type(t) is int and t in (0,1) for t in y),'audit gold');mask={};errors=[]
    for key,r in rows.items():
        p=r['predictions'];check(len(p)==n and all(type(t) is int and t in (0,1) for t in p),'integer predictions')
        m=mask[key]=[int(a==b) for a,b in zip(p,y)];loss=r['cross_entropy'];ep=report['endpoints'][key]
        check(r['n']==n and sum(m)==r['correct'] and ep==dict(n=n,correct=sum(m),accuracy=sum(m)/n,cross_entropy=loss),'endpoint arithmetic')
        if key in NEW:
            values=r['logits'];check(len(values)==n and all(len(z)==2 and all(type(t) is float and math.isfinite(t) for t in z) for z in values),'score shape')
            check(p==[int(v>u) for u,v in values],'argmax');z=[v[1-label]-v[label] for v,label in zip(values,y)]
            ce=math.fsum(max(q,0)+math.log1p(math.exp(-abs(q))) for q in z)/n;errors.append(abs(ce-loss));check(math.isclose(ce,loss,rel_tol=1e-6,abs_tol=1e-7),'new CE')
    hist={};bykey=sorted(range(n),key=keys.__getitem__)
    for a,b in CONTRASTS:
        name=a+'_minus_'+b;info=report['contrasts'][name];parts=[];fold=[];ces=[];check(len(info['pairs'])==4,'pair count')
        for j,prefix in enumerate(BASES):
            u,v=prefix+'-'+a,prefix+'-'+b;change=[l-r for l,r in zip(mask[u],mask[v])];parts.append(change);fold.append(sum(change)/n);ces.append(rows[u]['cross_entropy']-rows[v]['cross_entropy'])
            check(info['pairs'][j]==dict(parent=prefix,fixed=change.count(1),lost=change.count(-1),difference=fold[-1],ce_change=ces[-1]),'pair')
        check(abs(info['mean']-sum(fold)/4)<1e-14 and abs(info['mean_ce_change']-sum(ces)/4)<1e-14 and abs(info['sample_sd']-statistics.stdev(fold))<1e-14,'means')
        hist[name]=dict(Counter(''.join('+' if t>0 else '-' if t<0 else '0' for t in col) for col in zip(*parts)))
        delta=np.array([sum(x[i] for x in parts) for i in bykey]);rg=np.random.default_rng(RNG);scores=[]
        for z in range(0,draws,128):scores.extend(delta[rg.integers(n,size=(min(128,draws-z),n))].sum(1)/(n*4))
        check(np.allclose(np.percentile(scores,[2.5,97.5]),info['interval'],rtol=0,atol=1.e-14),'resampling')
    return dict(patterns=hist,ordered_parents=list(BASES),draws=draws,new=8*n,reused=4*n,checked=12*n,max_new_ce_error=max(errors),prior_ce='Pinned parent report; historical logits not available for independent recomputation.')
