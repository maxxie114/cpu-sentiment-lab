"""Independently seal one exploratory refinement selection and the single secondary evaluation."""
import argparse
import json
import time
from pathlib import Path

from .data import HASHES,SOURCE,fetch_files,load_split,sha256
from .kd import paired,student_predict,summary
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_deploy import validate_amendment
from .repr_train import utc
from .scratch_plus import hashes
from .util import cpu,get_json,put_json,rss_mb

FILES=('refinement-protocol.json','refinement-code-lock.json','refinement-decision.json','refinement-attempts.json','refinement-dev.json')


def verify_base(a):
    amended=validate_amendment(a)
    p=a.out/'deployment-freeze.json'; f=get_json(p)
    if (f['amendment_evaluation_freeze_sha256']!=sha256(a.out/'evaluation-freeze.json')
        or f['deployment_protocol_sha256']!=sha256(a.out/'deployment-protocol.json')
        or f['deployment_code_lock_sha256']!=sha256(a.out/'deployment-code-lock.json')
        or f['deployment_source_sha256']!=sha256(Path(__file__).with_name('repr_deploy.py'))
        or any(f['primary'].get(k)!=v for k,v in amended['primary'].items())):
        raise ValueError('Pre-refinement deployment freeze changed')
    return f


def freeze(a):
    start=time.monotonic()
    p=a.out/'refinement-freeze.json'
    if p.exists() or (a.out/'secondary-opened.json').exists() or list(a.data.rglob('*.test')):
        raise ValueError('Refinement already frozen or test accessed')
    f=verify_base(a); code=get_json(a.out/'refinement-code-lock.json')
    if (code['source_sha256']!=sha256(Path(__file__).with_name('repr_refine.py')) or
        code['protocol_sha256']!=sha256(a.out/'refinement-protocol.json')):raise ValueError('Refinement code changed')
    dev=get_json(a.out/'refinement-dev.json'); runs=get_json(a.out/'refinement-attempts.json'); d=get_json(a.out/'refinement-decision.json')
    orig=f['deployment']; arms=dict(f['primary']); selected=orig
    if len(runs)==2 and all(r['status']=='complete' for r in runs):
        def rank(name,m):return (-m['accuracy'],-m['macro_f1'],name)
        new=min(runs,key=lambda r:rank(r['name'],dev[r['name']]))
        if rank(new['name'],dev[new['name']])<rank(orig['record']['name'],orig['dev']):
            bundle=a.out/new['bundle']; m,_,_=load_bundle(bundle)
            if sum(v.numel() for v in m.parameters())!=new['parameters']:raise ValueError('Refinement parameter mismatch')
            selected=dict(record=new,bundle_sha256=hashes(bundle),evaluated_as='deployment',dev=dev[new['name']])
            arms['deployment']={k:selected[k] for k in ('record','bundle_sha256')}
    out=dict(f,primary=arms,deployment=selected,prior_deployment_freeze_sha256=sha256(a.out/'deployment-freeze.json'),
             refinement_source_sha256=sha256(Path(__file__)),refinement_reports={n:sha256(a.out/n) for n in FILES},
             refinement_final_frozen_at_utc=utc(),refinement_elapsed_seconds=d['elapsed_seconds'],
             refinement_finalize_seconds=time.monotonic()-start)
    put_json(p,out); print('final freeze',sha256(p),'deployment',selected['record']['name'],'dev',selected['dev']['accuracy'],flush=True)


def secondary(a,cfg):
    start=time.monotonic(); base=verify_base(a)
    p=a.out/'refinement-freeze.json'; f=get_json(p)
    if (f['prior_deployment_freeze_sha256']!=sha256(a.out/'deployment-freeze.json')
        or f['refinement_source_sha256']!=sha256(Path(__file__))
        or any(sha256(a.out/n)!=h for n,h in f['refinement_reports'].items())
        or any(f['primary'].get(k)!=v for k,v in base['primary'].items() if k!='deployment')):
        raise ValueError('Final refinement freeze changed')
    counted=(f['elapsed_seconds']+get_json(a.out/'features.json')['elapsed_seconds']+f['amendment_elapsed_seconds']+
             f['deployment_freeze_seconds']+f['refinement_elapsed_seconds']+f['refinement_finalize_seconds'])
    if cfg['budget_seconds']-counted<90:raise TimeoutError('Insufficient reserve for secondary evaluation')
    models={}
    for arm,r in f['primary'].items():
        b=a.out/r['record']['bundle']
        if hashes(b)!=r['bundle_sha256']:raise ValueError('Frozen student changed')
        models[arm]=load_bundle(b)
    with (a.out/'secondary-opened.json').open('x') as marker:
        json.dump(dict(freeze_sha256=sha256(p),opened_at_utc=utc()),marker)
    fetch_files(a.data/'sst',SOURCE,{k:v for k,v in HASHES.items() if k.endswith('.test')})
    rows=load_split(a.data/'sst','test'); labels=[r.label for r in rows]
    pred={k:student_predict(m,list(zip(teacher_tokens(t,rows,cfg['max_length']),labels)),cfg['batch']) for k,(m,t,_) in models.items()}
    comparisons=[('feature','ce'),('feature','logit'),('logit','ce')]
    if 'continuation' in models:comparisons += [('continuation','feature'),('continuation','ce')]
    if 'deployment' in models:comparisons += [('deployment','feature'),('deployment','ce')]
    out=dict(freeze_sha256=sha256(p),metrics={k:summary(labels,y) for k,y in pred.items()},
             paired={f'{x}_minus_{y}':paired(labels,pred[x],pred[y],cfg) for x,y in comparisons},
             deployment_evaluated_as=f['deployment']['evaluated_as'],historical_original_train_test_duplicate_groups=2,
             known_test=True,elapsed_seconds=time.monotonic()-start,rss_mib=rss_mb())
    put_json(a.out/'secondary.json',out); print(json.dumps(out),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['freeze','secondary'])
    p.add_argument('--config',type=Path,default=Path('configs/repr-prespecified.json'))
    p.add_argument('--aux-config',type=Path,default=Path('configs/repr-auxiliary.json'))
    for n in ('data','teacher','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args(); cfg=get_json(a.config); cpu(cfg['threads']); (freeze(a) if a.action=='freeze' else secondary(a,cfg))


if __name__=='__main__':main()
