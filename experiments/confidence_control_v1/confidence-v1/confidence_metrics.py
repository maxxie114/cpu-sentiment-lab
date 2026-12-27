"""Post-freeze calculations for the confidence study. No teacher or dev loading."""
import math
import numpy as np
from frozen_cache import check
from paired_analysis import binary

SEEDS=(503,509,521)
CONTRASTS=(('aligned','rotated'),('aligned','capped'),('capped','replay'))
NAMES={f'{s}-{v}' for s in SEEDS for v in ('replay','capped','aligned','rotated')}


def statistics(keys,gold,records,draws=20000):
    n=len(keys)
    check(n>0 and all(type(x) is str and x for x in keys),'empty grouping key')
    check(set(records)==NAMES and type(draws) is int and draws>0,'arm inventory or draw count')
    y=binary(gold,n);hits={};endpoints={}
    for name in sorted(records):
        r=records[name];check(r['name']==name and type(r['n']) is int and r['n']==n,'row identity')
        pred=binary(r['predictions'],n);h=(pred==y).astype(np.int8);hits[name]=h
        check(type(r['correct']) is int and r['correct']==int(h.sum()),'wrong correctness count')
        check(type(r['cross_entropy']) is float and math.isfinite(r['cross_entropy']) and r['cross_entropy']>=0,'loss')
        endpoints[name]=dict(correct=int(h.sum()),n=n,accuracy=float(h.mean()),cross_entropy=r['cross_entropy'])
    groups={v:i for i,v in enumerate(sorted(set(keys)))};g=np.asarray([groups[k] for k in keys]);size=np.bincount(g)
    effects=[];comparisons={}
    for t,c in CONTRASTS:
        rows=[];changes=[]
        for s in SEEDS:
            tname=f'{s}-{t}';cname=f'{s}-{c}'
            diff=hits[tname]-hits[cname];changes.append(diff)
            rows.append(dict(seed=s,difference=float(diff.mean()),corrected=int((diff>0).sum()),newly_wrong=int((diff<0).sum()),
                             ce_change=endpoints[tname]['cross_entropy']-endpoints[cname]['cross_entropy']))
        totals=np.sum(changes,axis=0,dtype=np.int64);effects.append(np.bincount(g,weights=totals,minlength=len(groups)))
        comparisons[t+'_minus_'+c]=dict(by_seed=rows,mean=float(totals.sum()/(3*n)),seed_sd=float(np.std(
             [r['difference'] for r in rows],ddof=1)),mean_ce_change=float(np.mean([r['ce_change'] for r in rows])))
    rng=np.random.default_rng(20261228);boot=[]
    for _ in range(draws):
        index=rng.integers(len(groups),size=len(groups));den=3*size[index].sum();boot.append([v[index].sum()/den for v in effects])
    for j,label in enumerate(comparisons):
        comparisons[label]['descriptive_percentile_95']=np.quantile(np.asarray(boot)[:,j],[.025,.975]).tolist()
    return dict(endpoints=endpoints,contrasts=comparisons,groups=len(groups),draws=draws,rng=20261228,
                primary='aligned_minus_rotated',secondary=['aligned_minus_capped','capped_minus_replay'],
                scope='Adaptive reused SST dev; three initialization seeds, one deterministic rotation, not independent validation.',
                nominee='unchanged seed201',original_test_opened=False)
