"""Cache-only operator. No model imports or forward calls. Both starts stay paired."""
from collections import Counter
from pathlib import Path
import math,time,hashlib,resource,os,shutil,argparse
import numpy as np
from identities import (ROOT,PLAN,GRAPH,PROTOCOL,MANIFEST,AUDIT,REPORT,ROOTS,GROUPS,GIANT,DRAWS,RNG,
                        STARTS,FOLDS,CONTROLS,POLICIES,parents,arm,need,near,pin,load,emit,sha)
from regroup import commit,checks

SEAL='0df93edfe6846b2b6c41a0f1e2ee69101b689630ecf0386e4926d42ade1d1c8d'


def endpoint(x,name,order,reference,fr,rc,expected):
    n=len(order);prediction=x['predictions'];lv=x['logits']
    need(x['arm']==name and x['model']==fr['models'][name] and x['indices']==commit(order) and x['marker']==rc['marker'],'student identity')
    need(len(lv)==len(prediction)==x['n']==expected['n']==n and all(type(a) is int and a in (0,1) for a in prediction),'binary predictions')
    need(all(len(row)==2 and all(type(v) is float and math.isfinite(v) for v in row) for row in lv),'finite logits')
    z=np.asarray(lv,dtype='f8');p=z.argmax(axis=1);need(np.array_equal(p,prediction),'negative ties')
    hit=(p==reference).astype('i8');cost=np.logaddexp(0.,z[np.arange(n),1-reference]-z[np.arange(n),reference])
    need(int(hit.sum())==x['correct']==expected['correct'] and near(float(cost.mean()),expected['ce']) and abs(cost.mean()-x['cross_entropy'])<1e-6,'reference arithmetic')
    # Scalar re-derivation with a separate decision and stable softplus formula.
    good=[int(int(v[1]>v[0])==int(t)) for v,t in zip(lv,reference)];gap=[row[1-int(y)]-row[int(y)] for row,y in zip(lv,reference)]
    ce=[max(0.,d)+math.log1p(math.exp(-abs(d))) for d in gap]
    need(np.array_equal(hit,good) and np.allclose(ce,cost,atol=1e-13,rtol=1e-13),'scalar extraction')
    return hit,cost,good,ce


def collect(a,net,matrix):
    g,s,audit,fr,report,rc=net;parts=[];losses=[];scalar=[];errors=[];seen=set()
    mf=load(a.cache/'manifest.json',MANIFEST);base=a.cache/'base';keys=load(base/'record.json',mf['base'])['arrays'];ids=np.load(pin(base/'root_ix.npy',keys['root_ix']),mmap_mode='r',allow_pickle=False)
    need(np.array_equal(ids[matrix[:,1]],matrix[:,2]),'reference mapping')
    raw=np.load(pin(base/'gold.npy',keys['gold']),allow_pickle=False,mmap_mode='r');need(len(raw)==66215,'reference file')
    for k in FOLDS:
        selection=matrix[matrix[:,0]==int(k)];ix=selection[:,1];y=np.asarray(raw[selection[:,2]],dtype='i8');n=len(ix);need(set(y.tolist())=={0,1},'binary training reference')
        good=np.empty((n,2,3),dtype='i8');cost=np.empty((n,2,3));slow={};source=report['folds'][k]
        for j,seed in enumerate(STARTS):
            for m,method in enumerate(POLICIES):
                key=arm(k,seed,method);tag=rc['caches'][key];need(tag not in seen,'unique student');seen.add(tag)
                x=load(a.scores/(key+'.json'),tag);prior=source['methods'][method]['seeds'][seed]
                bits,ce,u,v=endpoint(x,key,ix,y,fr,rc,prior);good[:,j,m]=bits;cost[:,j,m]=ce;slow[j,m]=(u,v);errors.append(abs(math.fsum(v)/n-prior['ce']))
        for m,method in enumerate(CONTROLS,1):
            name='aligned_minus_'+method;d=good[:,:,0]-good[:,:,m];patterns=Counter(''.join('-0+'[int(z+1)] for z in row) for row in d);need(patterns==audit['patterns'][k][name],'paired sign cells')
            for j,seed in enumerate(STARTS):
                c=source['contrasts'][name]['seeds'][seed];need(c['fixed']==int((d[:,j]>0).sum()) and c['lost']==int((d[:,j]<0).sum()),'earlier switches')
        for i in range(n):
            scalar.append((int(selection[i,3]),[[slow[j,m][0][i] for m in range(3)] for j in (0,1)],[[slow[j,m][1][i] for m in range(3)] for j in (0,1)]))
        parts.append(good);losses.append(cost)
    need(len(seen)==24 and len(scalar)==ROOTS and max(errors)<1e-12,'prior audit')
    return np.concatenate(parts),np.concatenate(losses),scalar,max(errors)


def aggregate_groups(group,hits,scalar,n_groups):
    count=np.bincount(group,minlength=n_groups);need(len(count)==n_groups and min(count)>0,'group coverage')
    v=np.zeros((n_groups,3),dtype='i8');v[:,0]=count
    for j in (1,2):np.add.at(v[:,j],group,(hits[:,:,0]-hits[:,:,j]).sum(1))
    alt=[[0,0,0] for _ in range(n_groups)]
    for label,starts,_ in scalar:
        alt[label][0]+=1
        for aligned,rotated,ordinary in starts:
            alt[label][1]+=aligned-rotated;alt[label][2]+=aligned-ordinary
    need(np.array_equal(v,alt),'individual cluster aggregation')
    return v


def summarize(hits,costs):
    n=len(hits);need(n>0 and hits.shape==costs.shape==(n,2,3),'panel size');methods={};changes={}
    for j,m in enumerate(POLICIES):
        z=hits[:,:,j];v=costs[:,:,j];seeds={k:dict(correct=int(z[:,i].sum()),ce=float(v[:,i].mean())) for i,k in enumerate(STARTS)}
        methods[m]=dict(correct=int(z.sum()),accuracy=float(z.mean()),ce=float(v.mean()),starts=seeds)
    for j,m in enumerate(CONTROLS,1):
        d=hits[:,:,0]-hits[:,:,j];seeds={k:dict(fixed=int((d[:,i]>0).sum()),lost=int((d[:,i]<0).sum())) for i,k in enumerate(STARTS)}
        changes[m]=dict(fixed=int((d>0).sum()),lost=int((d<0).sum()),net=int(d.sum()),delta=float(d.mean()),loss_delta=methods['aligned']['ce']-methods[m]['ce'],starts=seeds)
    return dict(roots=n,decisions=2*n,methods=methods,changes=changes)


def scalar_summary(rows,z):
    n=len(rows);need(n==z['roots'],'scalar roots');errors=[]
    for m,method in enumerate(POLICIES):
        for i,seed in enumerate(STARTS):
            part=z['methods'][method]['starts'][seed];need(part['correct']==sum(b[i][m] for _,b,_ in rows),'aggregate hits')
            errors.append(abs(math.fsum(c[i][m] for _,_,c in rows)/n-part['ce']))
            if m:
                signs=Counter(b[i][0]-b[i][m] for _,b,_ in rows)
                need(z['changes'][method]['starts'][seed]==dict(fixed=signs[1],lost=signs[-1]),'aggregate switches')
    need(max(errors)<1.e-12,'aggregate cost');return max(errors)


def omissions(stats):
    # Standard sum-minus-one; checked with disjoint prefix and suffix sums instead.
    reduced=stats.sum(axis=0)-stats
    prefix=np.vstack([np.zeros(3,dtype='i8'),np.cumsum(stats[:-1],axis=0)])
    suffix=np.vstack([np.cumsum(stats[:0:-1],axis=0)[::-1],np.zeros(3,dtype='i8')])
    need(np.array_equal(reduced,prefix+suffix) and np.all(reduced[:,0]>0),'deletion reconstruction')
    out={}
    for j,m in enumerate(CONTROLS,1):
        net=reduced[:,j];den=2*reduced[:,0];v=net/den
        from fractions import Fraction
        exact=[Fraction(int(x),2*int(n)) for n,x in zip((prefix+suffix)[:,0],(prefix+suffix)[:,j])]
        need(float(min(exact))==min(v) and float(max(exact))==max(v) and sum(x>=Fraction(1,100) for x in exact)==int((100*net>=den).sum()),'deletion ranges')
        out[m]=dict(minimum=float(min(v)),maximum=float(max(v)),positive=int((net>0).sum()),ties=int((net==0).sum()),negative=int((net<0).sum()),reaching_one_pp=int((net*100>=den).sum()))
    return out


def bootstrap(stats,largest,draws=DRAWS,seed=RNG):
    # Independent PCG64 streams of the same fixed seed; different block sizes and reductions.
    k=len(stats);need(stats.shape==(k,3) and stats.dtype==np.int64 and min(stats[:,0])>0 and np.all(np.abs(stats[:,1:])<=2*stats[:,:1]),'cluster arithmetic')
    need(int(stats[:,0].argmax())==largest and int((stats[:,0]==max(stats[:,0])).sum())==1,'unique largest')
    rg=np.random.default_rng(seed);need(type(rg.bit_generator).__name__=='PCG64','generator');counts=np.empty((draws,4),dtype='i8')
    for off in range(0,draws,64):
        n=min(64,draws-off);ix=rg.integers(k,size=(n,k),dtype=np.int64)
        counts[off:off+n,:3]=stats[ix].sum(1);counts[off:off+n,3]=(ix==largest).sum(1)
    alt=np.random.Generator(np.random.PCG64(seed))
    for off in range(0,draws,37):
        n=min(37,draws-off);flat=alt.integers(0,k,size=n*k,dtype='i8');b=np.bincount(flat+np.repeat(k*np.arange(n),k),minlength=n*k).reshape(n,k)
        need(np.all(b.sum(1)==k) and np.array_equal(b@stats,counts[off:off+n,:3]) and np.array_equal(b[:,largest],counts[off:off+n,3]),'draw-by-draw arithmetic')
    return counts


def frequencies(draws):
    n=len(draws);roots=draws[:,0];copies=draws[:,3];meta=dict(draws=n,rng=RNG,root_min=int(min(roots)),root_max=int(max(roots)),root_sum=int(roots.sum()),
         zero=int((copies==0).sum()),once=int((copies==1).sum()),multiple=int((copies>1).sum()),controls={})
    hist={}
    for j,m in enumerate(CONTROLS,1):
        den=roots*2;num=draws[:,j];pairs=Counter(zip(map(int,den),map(int,num)))
        # No IDs, cluster outputs or draw order; each key is an entire resample aggregate.
        hist[m]={f'{d}:{t}':count for (d,t),count in sorted(pairs.items())}
        z=np.quantile(num/den,[.025,.975],method='inverted_cdf');meta['controls'][m]=dict(interval=z.tolist(),nonpositive=int(np.count_nonzero(num<=0)))
    return hist,meta


def run(a):
    need(not (a.out/'results.json').exists() and not (a.out/'frequencies.json').exists() and shutil.disk_usage(a.out).free>=1010000000,'output and reserve');pin(ROOT/'PLAN.md',PLAN)
    seal=load(a.out/'membership.json',SEAL);need(seal['source']==sha(ROOT/'regroup.py') and seal['plan']==PLAN and seal['graph']==GRAPH and seal['protocol']==PROTOCOL,'membership receipt')
    parents_=parents(a.students,a.structural);matrix=np.load(pin(a.out/'private-map.npy',seal['group_map']),allow_pickle=False);need(checks(matrix,*parents_[:2])==seal['root_histogram'],'membership reconstruction')
    tic=time.monotonic();cpu=time.process_time();hits,costs,scalar,err=collect(a,parents_,matrix);groups=matrix[:,3];stats=aggregate_groups(groups,hits,scalar,GROUPS)
    largest=int(np.argmax(stats[:,0]));need(int(stats[largest,0])==GIANT,'designated group');panels={}
    for key,mask in [('all',groups>=0),('largest',groups==largest),('remaining',groups!=largest)]:
        rows=[t for t in scalar if key=='all' or ((t[0]==largest)==(key=='largest'))];p=panels[key]=summarize(hits[mask],costs[mask]);err=max(err,scalar_summary(rows,p))
    print('Verified original histories and 29,232 decisions; 4,232 represented components. No new fits or predictions.',flush=True)
    deletions=omissions(stats);draws=bootstrap(stats,largest);hist,meta=frequencies(draws)
    prior=parents_[4];intervals={m:prior['pooled']['contrasts']['aligned_minus_'+m]['interval'] for m in CONTROLS}
    for m in CONTROLS:
        old=prior['pooled']['contrasts']['aligned_minus_'+m];z=panels['all']['changes'][m]
        need(z['fixed']==old['fixed'] and z['lost']==old['lost'] and z['delta']==old['difference'] and near(z['loss_delta'],old['ce_change']),'parent total')
    path=a.out/'frequencies.json';emit(path,hist,True)
    r=dict(plan=PLAN,membership=SEAL,graph=GRAPH,original_audit=AUDIT,original_report=REPORT,original_intervals=intervals,
           outputs=panels,leave_out=deletions,bootstrap=meta,distribution=sha(path),new_predictions=0,new_fits=0,
           audit=dict(endpoints=24,decisions=29232,max_mean_ce_difference=err,checked_deletions=GROUPS,checked_draws=len(draws),wall_s=time.monotonic()-tic,cpu_s=time.process_time()-cpu,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
           source={n:sha(ROOT/n) for n in ('identities.py','regroup.py','sensitivity.py','test_operator.py')})
    emit(a.out/'results.json',r);print('Compared all cluster omissions and all 20,000 resample counts and denominators.');print('Frequencies',sha(path),'results',sha(a.out/'results.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','students','structural','scores','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
