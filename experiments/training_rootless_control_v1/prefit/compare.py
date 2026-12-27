"""One post-freeze paired analysis. Only PR63 purged caches for old folds 1–4."""
import json,math,resource,time,os
from collections import Counter
from pathlib import Path
import numpy as np
import grouped as op
import verify_design as d
from verify_design import need,sha,pin,load,write,ROOTS,OLD,BLOCKS,VIEWS,near

def summary(y,margin):
    need(0<len(y) and margin.shape==y.shape and y.ndim==1 and set(y)<={0,1} and np.all(np.isfinite(margin)),'binary panel')
    correct=(margin>0)==y;loss=np.logaddexp(0.,(1.-2.*y)*margin);n=len(y);good=int(correct.sum());ce=float(loss.mean())
    gap=[(1-2*int(t))*float(v) for v,t in zip(margin,y)];ind=math.fsum(max(0.,x)+math.log1p(math.exp(-abs(x))) for x in gap)/n
    need(sum(int(t)==int(v>0) for v,t in zip(margin.tolist(),y.tolist()))==good and near(ind,ce),'scalar check')
    return dict(n=n,correct=good,accuracy=good/n,ce=ce,loss_sum=float(loss.sum()))

def change(y,x,old):
    fresh=summary(y,x);base=summary(y,old);delta=((x>0)==y).astype('i8')-((old>0)==y).astype('i8');fixed=int((delta>0).sum());lost=int((delta<0).sum())
    pairs=Counter((int(a>0)==int(t),int(b>0)==int(t)) for t,a,b in zip(y,x,old));need(pairs[True,False]==fixed and pairs[False,True]==lost and fixed-lost==fresh['correct']-base['correct'],'paired reconstruction')
    return dict(grouped=fresh,historical=base,fixed=fixed,lost=lost,net=fixed-lost,delta=(fixed-lost)/len(y),loss_delta=fresh['ce']-base['ce']),delta

def cluster_stats(groups,delta):
    n=int(groups.max())+1;need(len(groups)==len(delta) and delta.shape==(len(groups),2) and set(groups.tolist())==set(range(n)) and np.all(abs(delta)<=1),'grouping')
    a=np.zeros((n,3),dtype='i8');a[:,0]=np.bincount(groups);np.add.at(a[:,1:],groups,delta);b=[[0,0,0] for _ in range(n)]
    for g,(x,y) in zip(groups,delta):b[g][0]+=1;b[g][1]+=int(x);b[g][2]+=int(y)
    need(np.array_equal(a,b),'cluster totals');return a

def sample(stats,draws=d.DRAWS,seed=d.RNG):
    k=len(stats);need(stats.shape==(k,3) and min(stats[:,0])>0 and np.all(abs(stats[:,1:])<=stats[:,:1]),'resampling input')
    rng=np.random.default_rng(seed);need(type(rng.bit_generator).__name__=='PCG64','generator');a=np.empty((draws,3),dtype='i8')
    for i in range(0,draws,64):
        count=min(64,draws-i);ix=rng.integers(0,k,size=(count,k),dtype='i8');a[i:i+count]=stats[ix].sum(1)
    gen=np.random.Generator(np.random.PCG64(seed))
    for i in range(0,draws,43):
        count=min(43,draws-i);ix=gen.integers(k,size=k*count,dtype=np.int64);hist=np.bincount(ix+k*np.repeat(np.arange(count),k),minlength=k*count).reshape(count,k)
        need(np.all(hist.sum(1)==k) and np.array_equal(hist@stats,a[i:i+count]),'resampling calculation')
    return a

def distributions(sampled):
    n=len(sampled);freq={};result=dict(roots_min=int(sampled[:,0].min()),roots_max=int(sampled[:,0].max()),roots_sum=int(sampled[:,0].sum()),draws=n,rng=d.RNG,intervals={})
    for j,v in enumerate(VIEWS,1):
        freq[v]=dict(Counter(f'{t}:{u}' for t,u in sampled[:,[0,j]]));values=sampled[:,j]/sampled[:,0];q=np.quantile(values,[.025,.975],method='inverted_cdf');result['intervals'][v]=q.tolist()
    return result,freq

def confirm(freeze,protocol,package):
    cells=d.constants()['cells'];need(freeze['protocol']==protocol and freeze['package']==package and set(freeze['records'])==set(freeze['ledger'])==set(cells),'full freeze')
    for key in cells:
        r=freeze['records'][key];need(r['block']+'-'+r['method']==key and r['protocol']==protocol,'cell key')

def assemble(a,data,freeze):
    spec,rows,y,jobs,matrix,refs=data;new={v:np.full(ROOTS,np.nan) for v in VIEWS};assigned=np.full(ROOTS,-1);old={v:np.full(ROOTS,np.nan) for v in VIEWS};prior=refs[3];scores=refs[4];earlier=[]
    for k in BLOCKS:
        fit,q=jobs[k];need(np.all(assigned[q]<0),'duplicate query');assigned[q]=int(k);b=spec['split']['blocks'][k];proof=op.independent(rows,fit,q,y[fit])
        for v in VIEWS:
            key=k+'-'+v;rec=freeze['records'][key];ledger=load(a.out/(key+'.closed'),freeze['ledger'][key]);folder=a.out/'fits'/key
            need(ledger['start']==sha(a.out/(key+'.open')) and ledger['record']==sha(folder/'record.json') and rec['fit_hash']==b['fit_hash'] and rec['query_hash']==b['query_hash'] and rec['n']==len(q) and rec['n_fit']==len(fit),'ledger and indices')
            need(all(rec[t]==proof[t] for t in ('width','vocab','unknown','empty')) and rec['scale']==proof['scale'][v],'feature checks')
            new[v][q]=op.margin_pair(folder,rec)[0]
    need(np.all(assigned>=0) and all(np.isfinite(t).all() for t in new.values()),'root coverage')
    for k in OLD:
        q=matrix[matrix[:,0]==int(k),1];info=spec['comparators'][k];tag=info['fit_hash'];need(info['query_hash']==op.lin.bytes_hash(q),'old roster order')
        for v in VIEWS:
            rec=prior['fits'][tag][v];need(rec['fold']==int(k)!=0 and rec['method']==v and rec['fit_hash']==tag and rec['query_hash']==info['query_hash'] and np.isnan(old[v][q]).all(),'excluded historical endpoints')
            old[v][q]=op.margin_pair(a.archive/tag/v,rec)[0];earlier.append(rec['score']);z=summary(y[q],old[v][q]);prior_z=scores[int(k)]['methods'][v]
            need(z['n']==prior_z['n'] and z['correct']==prior_z['correct'] and near(z['ce'],prior_z['ce']),'PR63 reproduction')
    need(len(set(earlier))==8 and all(set(np.flatnonzero(np.isfinite(t)))==set(matrix[:,1]) for t in old.values()),'exact old subset')
    return new,assigned,old

def material(net,n):return 100*net<=-n

def analyze(a):
    out=a.out;op.disk(out);need(not (out/'analysis-start.json').exists() and not (out/'results.json').exists(),'no repeat')
    frozen=load(out/'freeze.json',a.freeze);confirm(frozen,a.pin,a.package_sha);data=op.prepare(a);spec,rows,y,jobs,matrix,refs=data
    need(a.archive.is_dir() and a.archive.resolve()!=out.resolve(),'historical archive');tic=time.monotonic();cpu=time.process_time()
    write(out/'analysis-start.json',dict(protocol=a.pin,freeze=a.freeze,earlier=d.FROZEN,started_ns=time.time_ns()))
    new,assigned,old=assemble(a,data,frozen);print('All ten new cells and eight prior purged lexical cells authenticated; no prior pilot or neural endpoint.',flush=True)
    blocks={};paired={};intersections={};changes=[]
    for k in BLOCKS:
        fit,q=jobs[k];blocks[k]=dict(fit_positive=int(y[fit].sum()),query_positive=int(y[q].sum()),methods={v:summary(y[q],new[v][q]) for v in VIEWS})
    for k in (*OLD,'all'):
        q=matrix[:,1] if k=='all' else matrix[matrix[:,0]==int(k),1];paired[k]={};intersections[k]={j:int(np.count_nonzero(assigned[q]==int(j))) for j in BLOCKS}
        for v in VIEWS:
            z,delta=change(y[q],new[v][q],old[v][q]);paired[k][v]=z
            if k=='all':changes.append(delta)
    pooled={v:summary(y[:ROOTS],new[v]) for v in VIEWS};stats=cluster_stats(matrix[:,3],np.stack(changes,axis=1));need(stats.shape==(d.G,3) and int(stats[:,0].sum())==d.N and int(stats[:,0].max())==368,'fixed groups')
    sample_info,hist=distributions(sample(stats));record=out/'frequencies.json';write(record,hist)
    findings=dict(protocol=a.pin,freeze=a.freeze,analysis=sha(out/'analysis-start.json'),primary=spec['primary'],material_drop=material(paired['all']['ratio']['net'],d.N),
        blocks=blocks,all_grouped=pooled,paired=paired,intersections=intersections,bootstrap=sample_info,distribution=sha(record),
        audit=dict(new_solver_pairs=2*ROOTS,old_solver_pairs=2*d.N,represented=d.G,checked_draws=d.DRAWS,checked_scales=10,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-tic))
    write(out/'results.json',findings);op.disk(out);print('Paired totals, losses and all draws verified. Aggregate',sha(out/'results.json'))
if __name__=='__main__':
    u=op.parser();u.add_argument('--archive',type=Path,required=True);u.add_argument('--freeze',required=True);a=u.parse_args();a.stage='compare'
    with op.isolate(a):analyze(a)
