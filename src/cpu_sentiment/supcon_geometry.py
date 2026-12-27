"""Post-hoc train-internal representation geometry, never a fresh evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .scratch_plus import batches,tensor_batch,hashes
from .util import cpu,get_json,put_json

@torch.inference_mode()
def representations(path,data,batch=96):
    model,_,_=load_bundle(path);model.eval(); captures=[]; output=[]
    handle=model.classifier[0].register_forward_hook(lambda m,i,o:captures.append(o.detach().cpu()))
    try:
        for ix in batches(data,batch):
            ids,mask,_=tensor_batch(data,ix);model(ids,mask)
            if len(captures)!=1:raise RuntimeError('Unexpected feature hook count')
            output.append(captures.pop())
    finally:handle.remove()
    return torch.cat(output)


def summary(z,y):
    if z.ndim!=2 or len(z)!=len(y) or len(z)==0:raise ValueError('Invalid representation geometry inputs')
    if not torch.isfinite(z).all():raise ValueError('Non-finite features')
    norm=F.normalize(z,dim=-1); groups=[norm[y==i] for i in (0,1)]
    if any(len(g)<2 for g in groups):raise ValueError('Need both classes')
    within=[]
    for group in groups:
        n=len(group);within.append(float(((group.sum(0)**2).sum()-(group*group).sum())/(n*(n-1))))
    between=float(torch.dot(groups[0].sum(0),groups[1].sum(0))/(len(groups[0])*len(groups[1])))
    centered=z-z.mean(0); s=torch.linalg.svdvals(centered);var=s.square();p=var/var.sum().clamp_min(1e-30)
    rank=float(torch.exp(-(p[p>0]*p[p>0].log()).sum()))
    return dict(n=len(y),n_per_class=[len(x) for x in groups],representation_width=int(z.shape[1]),
                within_class_cosine=within,between_class_cosine=between,centered_variance_effective_rank=rank)


def main():
    p=argparse.ArgumentParser()
    for n in ('data','base','out','prior'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    root=Path('/agent/workspace/recovery');ctrl=root/'rdrop-run';fr=get_json(a.out/'freeze.json');cf=get_json(ctrl/'freeze.json')
    if sha256(ctrl/'freeze.json')!='703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f':raise ValueError('Control freeze mismatch')
    if list(a.data.rglob('*.test')):raise ValueError('Test inputs forbidden')
    _,_,rows,_,_,_=inputs(a.data,get_json(a.prior));_,tok,_=load_bundle(a.base)
    data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));y=torch.tensor([r.label for r in rows])
    paths={'fixed-random-201':a.base}
    for arm,freeze,run in [('supcon',fr,a.out),('two-pass-control',cf,ctrl)]:
      for seed in (401,409):
        r=next(q for q in freeze['arms'] if q['arm']==arm and q['seed']==seed)
        path=run/'arms'/f'{arm}-{seed}'/'bundle'
        if hashes(path)!=r['bundle_sha256']:raise ValueError('Frozen model changed')
        paths[f'{arm}-{seed}']=path
    if sha256(a.base/'model.safetensors')!='48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a':raise ValueError('Candidate mismatch')
    result={k:dict(model_sha256=sha256(v/'model.safetensors'),**summary(representations(v,data),y)) for k,v in paths.items()}
    out=dict(split='historical reused train-internal roots, post-hoc',adaptive_after_dev=True,results=result,
             caveat='Descriptive representation geometry, not an independent evaluation or selection rule.',original_test_opened=False)
    put_json(a.out/'geometry.json',out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
