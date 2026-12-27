"""Post-hoc train-internal geometry for frozen new-seed replication."""
import argparse,json
from pathlib import Path
import torch
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .scratch_plus import hashes
from .supcon_geometry import representations,summary
from .supcon_within import within_rank
from .util import cpu,get_json,put_json


def main():
    p=argparse.ArgumentParser()
    for n in ('data','base','out','prior'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    if list(a.data.rglob('*.test')):raise ValueError('Test inputs forbidden')
    if sha256(a.base/'model.safetensors')!='48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a':raise ValueError('Candidate mismatch')
    if sha256(a.out/'freeze.json')!='eb323e0c7b5b259069477f68dc9d5f71203f0b01ccbcacd4c7757145bd234b51':raise ValueError('Replication freeze mismatch')
    fr=get_json(a.out/'freeze.json');_,_,rows,_,_,_=inputs(a.data,get_json(a.prior));_,tok,_=load_bundle(a.base)
    data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));y=torch.tensor([r.label for r in rows]);paths={'fixed-random-201':a.base}
    for r in fr['arms']:
        name=f"{r['arm']}-{r['seed']}";q=a.out/'arms'/name/'bundle'
        if hashes(q)!=r['bundle_sha256']:raise ValueError('Frozen model changed')
        paths[name]=q
    results={}
    for name,path in paths.items():
        z=representations(path,data);results[name]=dict(model_sha256=sha256(path/'model.safetensors'),overall=summary(z,y),within=within_rank(z,y))
    out=dict(split='historical reused train-internal roots, post-hoc',adaptive_after_dev=True,results=results,
             caveat='Effective rank describes variance concentration, not proof of retained information or independent generalization.',original_test_opened=False)
    put_json(a.out/'geometry.json',out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
