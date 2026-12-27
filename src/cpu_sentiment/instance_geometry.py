"""Post-hoc class-centered geometry for frozen instance and earlier representations."""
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
    a=p.parse_args();cpu(1);root=Path('/agent/workspace/recovery')
    if list(a.data.rglob('*.test')):raise ValueError('Test inputs forbidden')
    if sha256(a.base/'model.safetensors')!='48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a':raise ValueError('Candidate mismatch')
    expected={'rdrop-run':'703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f',
              'supcon-run':'faf07fdeec1eab64d94bdd0b3d8c0dd015af5e2dff94bae91a89a56424166fe6',
              'instance-run-v2':'6c7824ce9592ee1cfcd1f241b5f1f4ca719ea9bbe9fafbd294fea7d0f01f0d16'}
    for name,h in expected.items():
        if sha256(root/name/'freeze.json')!=h:raise ValueError('Freeze changed: '+name)
    if a.out.resolve()!=(root/'instance-run-v2').resolve():raise ValueError('Wrong frozen study output')
    _,_,rows,_,_,_=inputs(a.data,get_json(a.prior));_,tok,_=load_bundle(a.base)
    data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));y=torch.tensor([r.label for r in rows])
    paths={'fixed-random-201':a.base}
    for run,arm in [('rdrop-run','two-pass-control'),('supcon-run','supcon'),('instance-run-v2','instance')]:
      fr=get_json(root/run/'freeze.json')
      for seed in (401,409):
        r=next(q for q in fr['arms'] if q['arm']==arm and q['seed']==seed);path=root/run/'arms'/f'{arm}-{seed}'/'bundle'
        if hashes(path)!=r['bundle_sha256']:raise ValueError('Frozen model changed')
        paths[f'{arm}-{seed}']=path
    results={}
    for name,path in paths.items():
        z=representations(path,data)
        results[name]=dict(model_sha256=sha256(path/'model.safetensors'),overall=summary(z,y),within=within_rank(z,y))
    out=dict(split='historical reused train-internal roots, post-hoc',adaptive_after_dev=True,results=results,
             caveat='Effective rank describes variance concentration and is not proof of information loss or independent generalization.',original_test_opened=False)
    put_json(a.out/'geometry.json',out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
