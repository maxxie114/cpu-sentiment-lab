"""Post-hoc geometry on the historical internal roots for fixed transfer models."""
import argparse,json
from pathlib import Path
import torch
from . import instance_transfer as study
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .scratch_plus import hashes
from .supcon_geometry import representations,summary
from .supcon_within import within_rank
from .util import cpu,get_json,put_json


def main():
    p=argparse.ArgumentParser()
    for n in ('data','base','out','prior','control'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1);roots,internal,_,train,valid=study.make_data(a);l=study.lock(a,roots,internal,train)
    if sha256(a.out/'freeze.json')!='2185468c0492f48d9d4ea21d6e0e80c19a9ca30ba2af04334e609ef31aa2b7e3':raise ValueError('Frozen study mismatch')
    fr=get_json(a.out/'freeze.json');study.validate_frozen_arms(a.out,fr,l)
    _,tok,_=load_bundle(a.base);data=list(zip(teacher_tokens(tok,internal,64),[r.label for r in internal]));y=torch.tensor([r.label for r in internal])
    paths={'fixed-pretext-student':a.base}
    for r in fr['arms']:
        name=f"{r['arm']}-{r['seed']}";q=a.out/'arms'/name/'bundle'
        if hashes(q)!=r['bundle_sha256']:raise ValueError('Frozen model changed')
        paths[name]=q
    results={}
    for name,path in paths.items():
        z=representations(path,data);results[name]=dict(model_sha256=sha256(path/'model.safetensors'),overall=summary(z,y),within=within_rank(z,y))
    out=dict(split='historical reused train-internal roots, post-hoc',adaptive_after_dev=True,results=results,
             caveat='Variance concentration only, not proof of information retention or independent generalization.',original_test_opened=False)
    put_json(a.out/'geometry.json',out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
