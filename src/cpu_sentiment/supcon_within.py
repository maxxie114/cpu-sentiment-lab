"""Post-hoc class-centered geometry on the reused historical internal split."""
import argparse
import json
from pathlib import Path
import torch
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .scratch_plus import hashes
from .supcon_geometry import representations
from .util import cpu,get_json,put_json


def within_rank(z,y):
    if z.ndim!=2 or len(z)!=len(y) or not torch.isfinite(z).all():raise ValueError('Invalid features')
    per=[]; residual=[]
    for k in (0,1):
        q=z[y==k]
        if len(q)<2:raise ValueError('Class too small')
        q=q-q.mean(0);residual.append(q)
        per.append(effective(q))
    return dict(per_class_effective_rank=per,pooled_class_centered_effective_rank=effective(torch.cat(residual)))


def effective(q):
    var=torch.linalg.svdvals(q).square();total=var.sum()
    if not torch.isfinite(total) or total<=1e-30:raise ValueError('Effective rank undefined for zero variance')
    p=var/total
    return float(torch.exp(-(p[p>0]*p[p>0].log()).sum()))


def main():
    p=argparse.ArgumentParser()
    for n in ('data','base','out','prior'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1);root=Path('/agent/workspace/recovery');ctrl=root/'rdrop-run'
    if list(a.data.rglob('*.test')):raise ValueError('Test inputs forbidden')
    if sha256(ctrl/'freeze.json')!='703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f':raise ValueError('Control freeze mismatch')
    if sha256(a.base/'model.safetensors')!='48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a':raise ValueError('Candidate mismatch')
    fr=get_json(a.out/'freeze.json');cf=get_json(ctrl/'freeze.json')
    _,_,rows,_,_,_=inputs(a.data,get_json(a.prior));_,tok,_=load_bundle(a.base)
    data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));y=torch.tensor([r.label for r in rows])
    paths={'fixed-random-201':a.base}
    for arm,freeze,run in [('supcon',fr,a.out),('two-pass-control',cf,ctrl)]:
      for seed in (401,409):
        r=next(q for q in freeze['arms'] if q['arm']==arm and q['seed']==seed);path=run/'arms'/f'{arm}-{seed}'/'bundle'
        if hashes(path)!=r['bundle_sha256']:raise ValueError('Frozen model changed')
        paths[f'{arm}-{seed}']=path
    result={k:dict(model_sha256=sha256(v/'model.safetensors'),**within_rank(representations(v,data),y)) for k,v in paths.items()}
    out=dict(split='historical reused train-internal roots, post-hoc',adaptive_after_dev=True,results=result,
             caveat='Class-centered effective ranks describe variance concentration, not proof of information loss or causal collapse.',original_test_opened=False)
    put_json(a.out/'geometry_within.json',out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
