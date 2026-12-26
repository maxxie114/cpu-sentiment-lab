"""Freeze a distinct best-dev deployment candidate without changing attribution arms."""
import argparse
import json
import time
from pathlib import Path

from .data import HASHES,SOURCE,fetch_files,load_split,sha256
from .kd import paired,student_predict,summary
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_amend import validate_core
from .repr_train import utc
from .scratch_plus import hashes
from .util import cpu,get_json,put_json,rss_mb


def validate_amendment(a):
    path=a.out/'evaluation-freeze.json'; f=get_json(path)
    core=validate_core(a)
    raw=Path(__file__).parent/'repr_amend.py'
    if (f['core_freeze_sha256']!=sha256(a.out/'freeze.json') or f['amendment_source_sha256']!=sha256(raw)
         or any(sha256(a.out/n)!=h for n,h in f['amendment_reports'].items())
         or any(f['primary'].get(k)!=v for k,v in core['primary'].items())):
        raise ValueError('Core attribution or amendment freeze changed')
    return f


def choose(core,continuations,dev):
    all_runs=[r for r in core if r['status']=='complete']
    if len(continuations)==2 and all(r['status']=='complete' for r in continuations):
        all_runs+=continuations
    if not all_runs or any(r['name'] not in dev for r in all_runs):
        raise ValueError('Missing completed-run dev results')
    return min(all_runs,key=lambda r:(-dev[r['name']]['accuracy'],-dev[r['name']]['macro_f1'],r['name']))


def freeze_deploy(a):
    start=time.monotonic()
    dest=a.out/'deployment-freeze.json'
    if dest.exists() or (a.out/'secondary-opened.json').exists() or list(a.data.rglob('*.test')):
        raise ValueError('Deployment already frozen or test accessed')
    base=validate_amendment(a)
    protocol=a.out/'deployment-protocol.json'
    code_path=a.out/'deployment-code-lock.json'
    code=get_json(code_path)
    if (code['locked_at_utc']>=base['frozen_at_utc'] or code['source_sha256']!=sha256(Path(__file__))
        or code['protocol_sha256']!=sha256(protocol) or get_json(protocol)['original_sst_dev_scores_exist']):
        raise ValueError('Deployment rule not locked before core dev scoring')
    d=get_json(a.out/'dev.json'); d.update(get_json(a.out/'amendment-dev.json'))
    best=choose(get_json(a.out/'attempts.json'),get_json(a.out/'amendment-attempts.json'),d)
    b=a.out/best['bundle']
    b_hash=hashes(b)
    model,_,_=load_bundle(b)
    if sum(p.numel() for p in model.parameters())!=best['parameters']:
        raise ValueError('Deployment bundle parameter count mismatch')
    selected=dict(record=best,bundle_sha256=b_hash)
    arms=dict(base['primary'])
    alias=next((name for name,v in arms.items() if v['record']['bundle']==best['bundle']),None)
    if alias is None:
        alias='deployment'
        arms[alias]=selected
    elif selected!=arms[alias]:
        raise ValueError('Deployment alias has a different frozen checkpoint')
    f=dict(base,primary=arms,amendment_evaluation_freeze_sha256=sha256(a.out/'evaluation-freeze.json'),
           deployment_protocol_sha256=sha256(protocol),deployment_code_lock_sha256=sha256(code_path),
           deployment_source_sha256=sha256(Path(__file__)),deployment_frozen_at_utc=utc(),
           deployment=dict(selected,evaluated_as=alias,dev=d[best['name']]),
           deployment_freeze_seconds=time.monotonic()-start)
    put_json(dest,f)
    print('deployment freeze',sha256(dest),'checkpoint',best['name'],'evaluated as',alias,
          'dev',d[best['name']]['accuracy'],flush=True)


def secondary(a,cfg):
    start=time.monotonic()
    base=validate_amendment(a)
    path=a.out/'deployment-freeze.json'; f=get_json(path)
    if (f['amendment_evaluation_freeze_sha256']!=sha256(a.out/'evaluation-freeze.json')
         or f['deployment_protocol_sha256']!=sha256(a.out/'deployment-protocol.json')
         or f['deployment_code_lock_sha256']!=sha256(a.out/'deployment-code-lock.json')
         or f['deployment_source_sha256']!=sha256(Path(__file__))
         or any(f['primary'].get(k)!=v for k,v in base['primary'].items())):
        raise ValueError('Deployment freeze changed')
    models={}
    for arm,r in f['primary'].items():
        b=a.out/r['record']['bundle']
        if hashes(b)!=r['bundle_sha256']:
            raise ValueError('Frozen student changed')
        models[arm]=load_bundle(b)
    with (a.out/'secondary-opened.json').open('x') as marker:
        json.dump(dict(freeze_sha256=sha256(path),opened_at_utc=utc()),marker)
    fetch_files(a.data/'sst',SOURCE,{k:v for k,v in HASHES.items() if k.endswith('.test')})
    rows=load_split(a.data/'sst','test'); labels=[r.label for r in rows]
    pred={k:student_predict(m,list(zip(teacher_tokens(t,rows,cfg['max_length']),labels)),cfg['batch'])
          for k,(m,t,_) in models.items()}
    comparisons=[('feature','ce'),('feature','logit'),('logit','ce')]
    if 'continuation' in models:comparisons += [('continuation','feature'),('continuation','ce')]
    if 'deployment' in models:comparisons += [('deployment','feature'),('deployment','ce')]
    out=dict(freeze_sha256=sha256(path),metrics={k:summary(labels,y) for k,y in pred.items()},
             paired={f'{x}_minus_{y}':paired(labels,pred[x],pred[y],cfg) for x,y in comparisons},
             deployment_evaluated_as=f['deployment']['evaluated_as'],historical_original_train_test_duplicate_groups=2,
             known_test=True,elapsed_seconds=time.monotonic()-start,rss_mib=rss_mb())
    put_json(a.out/'secondary.json',out)
    print(json.dumps(out),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze','secondary'])
    p.add_argument('--config',type=Path,default=Path('configs/repr-prespecified.json'))
    p.add_argument('--aux-config',type=Path,default=Path('configs/repr-auxiliary.json'))
    for name in ('data','out','teacher'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args(); cfg=get_json(a.config); cpu(cfg['threads'])
    if a.action=='freeze':freeze_deploy(a)
    else:secondary(a,cfg)


if __name__=='__main__':main()
