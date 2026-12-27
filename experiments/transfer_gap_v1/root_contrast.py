"""Training-only feasibility for a subsequent experiment, not part of the nine-arm fit.

Return positive-class probabilities at T=2.5. These are ALREADY softened;
applying softmax a second time, or sending them through the old cap, is wrong.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from signal_audit import verify, PINS, require

T=2.5
SEED=2026122701


def sigmoid(x):
    return np.exp(-np.logaddexp(0.,-x))


def schedule(margins,labels,lengths):
    m=np.asarray(margins,dtype=np.float64);g=np.asarray(labels);lens=np.asarray(lengths)
    require(m.ndim==1 and len(m)>0 and np.isfinite(m).all(),'bad margins')
    require(g.dtype.kind in 'iu' and g.shape==m.shape and np.isin(g,[0,1]).all(),'bad labels')
    require(lens.dtype.kind in 'iu' and lens.shape==m.shape and lens.min()>=3 and lens.max()<=64,'bad lengths')
    strata={};rng=np.random.Generator(np.random.PCG64(SEED))
    for i,(v,y,n) in enumerate(zip(m,g,lens)):
        # Group ties separately so moving a confidence value cannot change the winner.
        key=(int(y),int(np.sign(v)),0 if n<=16 else 1 if n<=32 else 2)
        strata.setdefault(key,[]).append(i)
    base=sigmoid(np.minimum(abs(m),5.)/T)
    real=base.copy();perm=np.arange(len(m));diff=[]
    for k in sorted(strata):
        ix=np.array(strata[k]);a=abs(m[ix]);mu=base[ix].mean()
        if (a>5).any():
            lo,hi=0.,1.
            for _ in range(64):
                mid=(lo+hi)/2
                if sigmoid(mid*a/T).mean()<mu:lo=mid
                else:hi=mid
            real[ix]=sigmoid(a*(lo+hi)/(2*T))
        if len(ix)>1:
            order=rng.permutation(ix);perm[order]=np.roll(order,1)
        diff.append(abs(real[ix].mean()-mu))
        require(np.array_equal(np.sort(real[ix]),np.sort(real[perm[ix]])),'histogram drift')
    require(max(diff)<1e-12 and sorted(perm.tolist())==list(range(len(m))),'mean or permutation drift')
    positive=lambda v:np.where(m>0,v,1-v)
    values=[positive(x) for x in (base,real,real[perm])]
    require(all(np.array_equal(x>.5,m>0) for x in values),'sign changed')
    return values,perm,dict(strata=len(strata),singleton_rows=sum(len(v)==1 for v in strata.values()),
                            max_stratum_mean_error=float(max(diff)))


def analyze(cache):
    meta=json.loads(verify(cache/'manifest.json',PINS['manifest']).read_bytes())
    require(meta['lock']==PINS['lock'],'wrong lock')
    base=cache/'base';rec=json.loads(verify(base/'record.json',meta['base']).read_bytes())
    def arr(d,r,n):return np.load(verify(d/(n+'.npy'),r['arrays'][n]),allow_pickle=False)
    roots=arr(base,rec,'root_ix');labels=arr(base,rec,'gold');lengths=arr(base,rec,'lengths')
    require(len(roots)==len(set(roots))==6047 and len(labels)==66215 and 0<=roots.min()<=roots.max()<len(labels),'root roster')
    logits=[];end=0
    for j,h in enumerate(meta['parts']):
        d=cache/f'part-{j:03d}';r=json.loads(verify(d/'record.json',h).read_bytes());z=arr(d,r,'logits')
        require(r['identity']['begin']==end and r['identity']['cache']==PINS['lock'],'row order')
        logits.append(z);end+=len(z)
    require(end==74749,'tensor rows')
    z=np.concatenate(logits)[roots];m=z[:,1]-z[:,0]
    values,perm,summary=schedule(m,labels[roots],lengths[roots]);b,c,d=values
    delta=np.abs(c-d);quant=lambda x:dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)))
    return dict(**summary,seed=SEED,T=T,n_roots=len(roots),moved=int((perm!=np.arange(len(roots))).sum()),
                clipped_vs_ordered_abs_p_delta=quant(abs(b-c)),ordered_vs_rotated_abs_p_delta=quant(delta),
                nonidentical_after_float32=int((c.astype('f4')!=d.astype('f4')).sum()),
                aligned_vs_shuffled_abs_single_row_positive_logit_gradient_delta_before_reduction=quant(.42*T*delta),
                input_manifest=PINS['manifest'],array_order=['capped','ordered','rotated'],
                arrays_float32_sha256=[hashlib.sha256(x.astype('<f4').tobytes()).hexdigest() for x in values],
                permutation_int64_sha256=hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest(),
                note='Feasibility only. No model trained or scored, no new human labels, no original test. Float64 mean match, float32 target hashes.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();v=analyze(a.cache)
    with a.out.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(v,indent=2))
