"""Post-hoc target fit on the same training phrases; not independent validation."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from . import phrase_target_train as study
from .data import sha256
from .model import load_bundle
from .scratch_plus import hashes
from .util import cpu,get_json,put_json


def main():
    p=argparse.ArgumentParser()
    for n in ('data','base','tree-a','tree-b','out','prior','control','teacher','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    if sha256(a.out/'freeze.json')!='623f2fdb44ea64f189576df9e2c0308023f6cf0a8cf475299f40676dfdeb1c1a':raise ValueError('Frozen phrase study mismatch')
    cfg,rows,roots,internal,dev,phrases,rootdata,valid=study.setup(a);l=study.lock(a,cfg,rows,roots,internal);f=get_json(a.out/'freeze.json')
    if f['lock_sha256']!=sha256(a.out/'lock.json'):raise ValueError('Freeze lock mismatch')
    paths={'fixed-seed201':a.base}
    for r in f['arms']:
        name=f"{r['arm']}-{r['seed']}";d=a.out/'arms'/name;n=len(study.plan(r['seed'],len(rows),len(roots),cfg))
        current=study.hardened.validate_done(d,r['arm'],r['seed'],f['lock_sha256'],l['batch_plan_sha256'][str(r['seed'])],n)
        if current!=r or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Frozen arm changed')
        paths[name]=d/'bundle'
    teacher=load_file(str(a.out/'teacher.safetensors'))['logits'];gold=torch.tensor([r.label for r in rows])
    split={'all':torch.ones(len(rows),dtype=torch.bool),'teacher_agrees':teacher.argmax(1).eq(gold),'teacher_disagrees':teacher.argmax(1).ne(gold)}
    results={}
    for name,path in paths.items():
        model,_,_=load_bundle(path);logits=study.hardened.predict(model,phrases);report={}
        for k,ix in split.items():
            n=int(ix.sum())
            if not n:report[k]=dict(n=0);continue
            z,y,t=logits[ix],gold[ix],teacher[ix];g,tl=study.target_losses(z,y,t,cfg)
            report[k]=dict(n=n,gold_correct=int(z.argmax(1).eq(y).sum()),teacher_agree=int(z.argmax(1).eq(t.argmax(1)).sum()),
                           mean_gold_target_kl=float(g),mean_teacher_target_kl=float(tl))
        results[name]=dict(model_sha256=sha256(path/'model.safetensors'),subsets=report)
    out=dict(split='same 1206 selected training phrases',adaptive_after_dev=True,results=results,original_test_opened=False,
             caveat='Train-target fit only, including a post-hoc 14-example disagreement slice; not validation, not new human labels, not model selection.')
    put_json(a.out/'train_target_probe.json',out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
