"""Descriptive only: what changed in the targets the student will actually see?"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import frozen_cache as ca


def describe(x):
    v=np.asarray(x,dtype=np.float64)
    if not np.isfinite(v).all():raise ValueError('nonfinite series')
    return dict(n=len(v),mean=float(v.mean()),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(v.max()))


def compute(folder,pin):
    base,seq,targets,_=ca.read_cache(folder,pin)
    all_logits=torch.from_numpy(np.concatenate([a[2] for a in targets.arrays]))
    orig=base['source_ix'].astype(np.int64);ed=np.arange(ca.GOLD,ca.N)
    margin=(all_logits[:,1]-all_logits[:,0]).clamp(-5,5)
    p=F.softmax(torch.stack([-margin/2,margin/2],1)/2.5,dim=1)
    diff=torch.abs(p[orig,1]-p[ed,1])
    key=['cls','changed_piece','unchanged_content_mean'];cos={k:[] for k in key}
    for i in range(0,len(ed),64):
        a=orig[i:i+64];b=ed[i:i+64];width=int(base['lengths'][a].max())
        _,left=targets.pick(a,width,True);_,right=targets.pick(b,width,True)
        distance=1-F.cosine_similarity(left,right,dim=3,eps=1e-6).double().clamp(-1,1)
        ids=base['tokens'];changed=torch.from_numpy(ids[a,:width]!=ids[b,:width]);valid=torch.from_numpy((ids[a,:width]!=0)&(ids[a,:width]!=101)&(ids[a,:width]!=102))
        keep=valid & ~changed
        if not bool((changed.sum(1)==1).all() and keep.any(1).all()):raise ValueError('alignment')
        cos['cls'].extend(distance[:,0,:].tolist());cos['changed_piece'].extend(distance[changed].tolist())
        cos['unchanged_content_mean'].extend(((distance*keep[:,:,None]).sum(1)/keep.sum(1)[:,None]).tolist())
    return dict(scope='Descriptive training-pair audit after cache creation. No student measurements or re-selection.',
                cache_manifest=pin,pairs=len(ed),temperature=2.5,margin_cap=5,
                same_clipped_margin=int((margin[orig]==margin[ed]).sum()),same_soft_target=int((p[orig]==p[ed]).all(1).sum()),
                abs_positive_target_probability_delta=describe(diff.numpy()),
                cosine_distance_projected_layers={k:{str(l):describe(np.asarray(v)[:,j]) for j,l in enumerate([3,6])} for k,v in cos.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--pin',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ca.cpu(2)
    result=compute(a.folder,a.pin);ca.save_new(a.out,ca.encoded(result));print(json.dumps(result,indent=2))
