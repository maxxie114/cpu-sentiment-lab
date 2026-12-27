"""Fixed paired statistics. No inference, data loader, CLI or split access.

For use only after an independent check of the complete frozen inventory.
Rows in all nine arm vectors must be bound to the same ordered dev digest.
"""
import math
import numpy as np
from frozen_cache import check
from paired_core import SEEDS, ARMS

DRAWS=20000
RNG=20261227
COMPARISONS=(('edit','replay'),('anneal','edit'))


def binary(v,n):
    check(type(v) is list and len(v)==n and all(type(x) is int and x in (0,1) for x in v),
          'non-integer, non-binary or wrong-length predictions')
    return np.asarray(v,dtype=np.int8)


def estimates(keys,gold,predictions,draws=DRAWS):
    """One identical group draw across all seeds and conditions for both contrasts."""
    n=len(keys);check(n>0 and all(type(k) is str and k for k in keys),'empty grouping key')
    check(type(draws) is int and draws>0,'bootstrap count')
    y=binary(gold,n)
    check(set(predictions)=={f'{s}-{a}' for s in SEEDS for a in ARMS},'endpoint inventory')
    hits={name:(binary(v,n)==y).astype(np.int8) for name,v in predictions.items()}
    results={name:dict(n=n,correct=int(v.sum()),accuracy=float(v.mean())) for name,v in hits.items()}
    idx={k:i for i,k in enumerate(sorted(set(keys)))}
    group=np.asarray([idx[k] for k in keys]);ng=len(idx);sizes=np.bincount(group)
    changes={};effects=[]
    for t,c in COMPARISONS:
        by_seed=[];delta=[]
        for seed in SEEDS:
            d=hits[f'{seed}-{t}']-hits[f'{seed}-{c}']
            by_seed.append(dict(seed=seed,corrected=int((d==1).sum()),newly_wrong=int((d==-1).sum()),
                                difference=float(d.mean())))
            delta.append(d)
        row_totals=np.sum(np.stack(delta).astype(np.int64),axis=0)
        changes[t+'_minus_'+c]=dict(by_seed=by_seed,mean=float(row_totals.sum()/(n*len(SEEDS))),
                                    seed_sd=float(np.std([r['difference'] for r in by_seed],ddof=1)))
        effects.append(np.bincount(group,weights=row_totals,minlength=ng))
    rng=np.random.default_rng(RNG);boot=np.empty((draws,len(effects)))
    for j in range(draws):
        ids=rng.integers(0,ng,size=ng)
        denominator=sizes[ids].sum()*len(SEEDS)
        boot[j]=[x[ids].sum()/denominator for x in effects]
    for j,r in enumerate(changes.values()):
        r['descriptive_percentile_95']=np.quantile(boot[:,j],[.025,.975]).tolist()
    return dict(endpoints=results,contrasts=changes,groups=ng,draws=draws,rng=RNG)


def bound_report(freeze,rows_digest,keys,gold,caches):
    # The caller, not this pure calculation, verifies the bytes of the freeze,
    # endpoint files, row loader and prediction caches against their known pins.
    n=872;check(len(keys)==n and freeze['original_test_opened'] is False,'split or row count')
    check(set(freeze['arms'])==set(caches) and len(caches)==9,'missing frozen endpoint')
    raw={};losses={}
    for name,r in caches.items():
        check(r['name']==name and r['endpoint']==freeze['arms'][name]['endpoint'] and
              r['rows']==rows_digest and r['n']==n and freeze['arms'][name]['steps']==5082,'identity drift')
        raw[name]=r['predictions'];losses[name]=r['cross_entropy']
        check(type(losses[name]) in (int,float) and math.isfinite(losses[name]) and losses[name]>=0,'bad loss')
    report=estimates(keys,gold,raw)
    for name,r in report['endpoints'].items():
        check(type(caches[name]['correct']) is int and r['correct']==caches[name]['correct'],'prediction count')
        r['cross_entropy']=losses[name]
    return dict(**report,primary='edit_minus_replay',secondary='anneal_minus_edit',
                original_test_opened=False,nominee='unchanged seed201',
                scope='Repeatedly reused original binary SST dev. Not independent validation.')
