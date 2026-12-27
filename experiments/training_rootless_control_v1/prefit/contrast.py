"""Single aggregate join on frozen lexical margins. Never run an old model."""
import time,resource,copy
from pathlib import Path
from collections import Counter
import numpy as np
import restore_rows as rr,verify_design as d,check_plan as cfg,grouped as g,compare as c
from verify_design import need,near,load,sha,pin,write,ROOTS,VIEWS,BLOCKS,OLD

def freeze_data(a,prepared,frozen):
    s,rows,y,jobs,matrix,(refs,baseline_jobs,labels)=prepared;old,prior_freeze,prior_result,ext=refs
    new={v:np.full(ROOTS,np.nan) for v in VIEWS};seen=set();nbonus=0;balances={}
    for k in BLOCKS:
        fit,q=jobs[k];base,ref=baseline_jobs[k];t=s['blocks'][k];need(np.array_equal(q,ref) and not seen.intersection(q),'query identity');seen.update(q);added=np.setdiff1d(fit,base,assume_unique=True)
        need(g.lin.bytes_hash(added)==t['addition_hash'] and len(added)==t['added'],'add-back identity');proof=g.independent(rows,fit,q,y[fit]);p=prior_result['blocks'][k]
        nbonus+=int(y[added].sum());balances[k]=dict(added_positive=int(y[added].sum()),fit_positive=int(y[fit].sum()),query_positive=int(y[q].sum()),previous_positive=int(y[base].sum()))
        need(int(y[fit].sum())==int(y[added].sum())+int(y[base].sum()) and int(y[base].sum())==p['fit_positive'] and int(y[q].sum())==p['query_positive'],'balance crosscheck')
        for v in VIEWS:
            key=k+'-'+v;rec=frozen['records'][key];receipt=load(a.out/(key+'.closed'),frozen['ledger'][key]);folder=a.out/'fits'/key
            need(receipt['start']==sha(a.out/(key+'.open')) and receipt['record']==sha(folder/'record.json') and rec['fit_hash']==t['fit_hash'] and rec['query_hash']==t['query_hash'] and rec['n']==len(q) and rec['n_fit']==len(fit),'new records')
            need(all(rec[z]==proof[z] for z in ('width','vocab','unknown','empty')) and rec['scale']==proof['scale'][v],'feature reconstruction');new[v][q]=g.margin_pair(folder,rec)[0]
    need(seen==set(range(ROOTS)) and all(np.isfinite(z).all() for z in new.values()),'query coverage')
    # Reuse only post-freeze receipt and paired-reference verification from the parent.
    b=copy.copy(a);b.out=a.baseline;b.pin=cfg.PRIOR;pin(b.out/'freeze.json',cfg.JOINT);pin(b.out/'protocol.json',cfg.PRIOR)
    baseline,lanes,historical=c.assemble(b,(old,rows,y,baseline_jobs,matrix,ext),prior_freeze)
    for k in BLOCKS:
        q=jobs[k][1];need(np.array_equal(np.flatnonzero(lanes==int(k)),q),'baseline alignment')
        for v in VIEWS:need(c.summary(y[q],baseline[v][q])==prior_result['blocks'][k]['methods'][v],'grouped metrics')
    return new,baseline,historical,balances

def stats(groups,deltas):
    base=c.cluster_stats(groups,deltas);need(np.all(base[:,0]>0),'positive group sizes');return base

def draws(groups,contrasts,seed,count=d.DRAWS):
    # Indexing and multiplicities are computed separately by the checked parent function.
    # The same seed and sorted group list keep paired samples identical across contrasts.
    freq={};bounds={};previous=None;common=None
    for key,deltas in contrasts.items():
        z=stats(groups,deltas);samples=c.sample(z,count,seed);meta,hist=c.distributions(samples)
        if previous is not None:need(np.array_equal(samples[:,0],previous),'shared denominators')
        previous=samples[:,0];common=dict(roots_min=meta['roots_min'],roots_max=meta['roots_max'],roots_sum=meta['roots_sum'],draws=count,rng=seed,components=len(z),largest=int(z[:,0].max()))
        bounds[key]=meta['intervals'];freq[key]=hist
    return dict(**common,intervals=bounds),freq

def check_bridge(add,residual,old,deficit):
    need(old['net']==-deficit and add['net']+old['net']==residual['net'] and near(add['loss_delta']+old['loss_delta'],residual['loss_delta']),'telescope')
    need(add['historical']==old['grouped'] and residual['historical']==old['historical'] and add['grouped']==residual['grouped'],'bridge pairing')
    return add['net']/deficit

def summarize(data,series):
    s,rows,y,jobs,matrix,(refs,_,groups)=data;new,baseline,historical,balances=series;prior_result=refs[2];full={};common={};recovery={};all_delta=[];restored_delta=[];resid_delta=[];wins={}
    for k in (*BLOCKS,'all'):
        q=jobs[k][1] if k!='all' else np.arange(ROOTS);full[k]={}
        for v in VIEWS:
            z,delta=c.change(y[q],new[v][q],baseline[v][q]);full[k][v]=z
            if k=='all':need(z['historical']==prior_result['all_grouped'][v],'parent all');all_delta.append(delta)
    for v in VIEWS:wins[v]=sum(full[k][v]['net']>0 for k in BLOCKS)
    for k in (*OLD,'all'):
        q=matrix[:,1] if k=='all' else matrix[matrix[:,0]==int(k),1];common[k]={}
        for v in VIEWS:
            add,da=c.change(y[q],new[v][q],baseline[v][q]);res,dr=c.change(y[q],new[v][q],historical[v][q]);old,do=c.change(y[q],baseline[v][q],historical[v][q]);need(np.array_equal(dr,da+do) and old==prior_result['paired'][k][v],'original panel')
            common[k][v]=dict(add=add,residual=res,old=old)
            if k=='all':
                recovery[v]=check_bridge(add,res,old,cfg.DEFICIT[v]);restored_delta.append(da);resid_delta.append(dr)
    fullstats,fullhist=draws(groups,dict(add=np.column_stack(all_delta)),cfg.SEEDS['all']);substats,subhist=draws(matrix[:,3],dict(add=np.column_stack(restored_delta),residual=np.column_stack(resid_delta)),cfg.SEEDS['common'])
    need((fullstats['components'],fullstats['largest'],substats['components'],substats['largest'])==(5213,436,4232,368),'group panels')
    return dict(full=full,common=common,balances=balances,won_blocks=wins,recovered_fraction=recovery,half_ratio=common['all']['ratio']['add']['net']>=34,bootstrap=dict(all=fullstats,common=substats)),dict(all=fullhist,common=subhist)

def run(a):
    g.disk(a.out);need(not (a.out/'analysis-start.json').exists() and not (a.out/'results.json').exists(),'repeat');f=load(a.out/'freeze.json',a.freeze);c.confirm(f,a.pin,a.package_sha);data=rr.prepare(a)
    need(a.baseline.is_dir() and a.archive.is_dir(),'private sources');start=time.monotonic();cpu=time.process_time();marker=a.out/'analysis-start.json'
    write(marker,dict(protocol=a.pin,freeze=a.freeze,grouped=cfg.JOINT,earlier=d.FROZEN,started_ns=time.time_ns()))
    series=freeze_data(a,data,f);print('Ten restored, ten frozen grouped and eight historical purged cells authenticated.',flush=True)
    results,hist=summarize(data,series);path=a.out/'frequencies.json';write(path,hist)
    out=dict(**results,protocol=a.pin,freeze=a.freeze,analysis=sha(marker),distribution=sha(path),audit=dict(restored_pairs=2*ROOTS,grouped_pairs=2*ROOTS,purged_pairs=2*d.N,scales=20,draws_per_population=d.DRAWS,checked_populations=2,cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    write(a.out/'results.json',out);g.disk(a.out);print('Verified all original-index pairings, telescoping and both resample populations. Aggregate',sha(a.out/'results.json'))
if __name__=='__main__':
    u=rr.parser();u.add_argument('--archive',type=Path,required=True);u.add_argument('--baseline',type=Path,required=True);u.add_argument('--freeze',required=True);a=u.parse_args();a.stage='compare'
    with rr.guard(a):run(a)
