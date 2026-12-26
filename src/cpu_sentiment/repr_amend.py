"""Pre-test dev-driven continuation authorized after the core protocol began."""
import argparse
import json
import time
from pathlib import Path

from safetensors.torch import load_file
import numpy as np
import torch

from .data import HASHES,SOURCE,fetch_files,load_split,sha256
from .kd import paired,student_predict,summary
from .kd_cache import digest,teacher_tokens
from .model import load_bundle
from .repr_aux import make_aux
from .repr_data import Targets,binary_read,bind,inputs,shards
from .repr_model import read_tokenizer
from .repr_train import evaluate,fit_phase,init,lock_inputs,rec_rank,utc
from .scratch_data import key
from .scratch_plus import hashes
from .util import cpu,get_json,put_json,rss_mb


def validate_core(a):
    freeze=get_json(a.out/'freeze.json')
    if freeze['inputs']!=lock_inputs(a.config,a.aux_config):
        raise ValueError('Core frozen instructions changed')
    if any(sha256(a.out/n)!=h for n,h in freeze['hashed_reports'].items()):
        raise ValueError('Core frozen reports changed')
    for r in freeze['primary'].values():
        if hashes(a.out/r['record']['bundle'])!=r['bundle_sha256']:
            raise ValueError('Core frozen checkpoint changed')
    return freeze


def amend(a,cfg):
    start=time.monotonic()
    for name in ('evaluation-freeze.json','secondary-opened.json','amendment-decision.json'):
        if (a.out/name).exists():
            raise ValueError('An amendment or secondary evaluation already started')
    core=validate_core(a)
    auth=get_json(a.out/'amendment.json')
    code_lock=get_json(a.out/'amendment-code-lock.json')
    if (code_lock['locked_at_utc']>=core['frozen_at_utc']
        or code_lock['source_sha256']!=sha256(Path(__file__))
        or code_lock['amendment_sha256']!=sha256(a.out/'amendment.json')):
        raise ValueError('Amendment implementation changed or was not sealed before core dev scoring')
    if auth['amended_at_utc']>=core['frozen_at_utc'] or auth['original_sst_dev_scored'] or auth['secondary_opened']:
        raise ValueError('Expected a pre-dev, pre-core-freeze amendment')
    if list(a.data.rglob('*.test')):
        raise ValueError('Secondary files are already present')
    acfg=get_json(a.aux_config)
    core_dev=get_json(a.out/'dev.json')
    gate=auth['replacement_gate']
    best_name=max(core_dev,key=lambda n:(core_dev[n]['accuracy'],core_dev[n]['macro_f1']))
    high=core_dev[best_name]['accuracy']
    f=core['primary']['feature']['record']
    feat=get_json(a.out/'features.json')
    plan=get_json(a.out/'study-lock.json')
    total_so_far=core['elapsed_seconds']+feat['elapsed_seconds']
    remain=cfg['budget_seconds']-total_so_far
    deadline=start+remain-90
    projected=360+plan['probe']['feature']['estimated_expanded_seconds']*(
        2*acfg['transfer_epochs']*acfg['max_snippets']/feat['expanded_rows']+
        2*acfg['root_epochs']*feat['root_rows']/feat['expanded_rows']*1.85)*gate['estimate_multiplier']
    base_aux=get_json(a.out/'aux-decision.json')
    eligible=high<gate['dev_threshold'] and remain>=max(gate['min_remaining_seconds'],projected) and not base_aux['eligible']
    decision=dict(eligible=eligible,checked_at_utc=utc(),core_max_dev_accuracy=high,core_max_dev_run=best_name,
                  remaining_seconds=remain,projected_seconds=projected,spent_core_seconds=total_so_far,
                  replaced_internal_gate=base_aux,selection_rule=auth['selection'], threshold=gate['dev_threshold'])
    put_json(a.out/'amendment-decision.json',decision)
    print('amendment gate:',json.dumps(decision),flush=True)
    primary=dict(core['primary'])
    attempts=[]; devs={}
    if eligible:
        # No new access to original dev predictions until both continuations are trained.
        tok=read_tokenizer(a.teacher)
        ex,roots,val,dev,rows,_=inputs(a.data,cfg)
        token=teacher_tokens(tok,rows,cfg['max_length'])
        binding=bind(rows,token,feat['tokenization'],cfg)
        teacher_cache=a.out/'training-features'
        if sha256(teacher_cache/'manifest.json')!=feat['manifest_sha256']:
            raise ValueError('Base teacher feature manifest changed')
        targets=Targets(shards(teacher_cache,binding,token,cfg),cfg['shard_rows'],cfg['feature_width'])
        typ=binary_read(a.out/'type-features.npy',feat['type_sha256'],
                        (cfg['arch']['vocab_size'],cfg['arch']['width']),np.float16)
        types=torch.from_numpy(typ.copy())
        index={r.id:i for i,r in enumerate(rows)}
        root_idx=[index[r.id] for r in roots]
        root_data=[(token[index[r.id]],r.label) for r in roots]
        internal=list(zip(teacher_tokens(tok,val,cfg['max_length']),[r.label for r in val]))
        try:
            ext,aux_targets=make_aux(a,cfg,acfg,{key(r.text) for r in rows+val+dev},deadline-300)
            sample=sorted(range(len(ex)),key=lambda i:digest(['repr-replay',ex[i].id]))[:len(ext)]
            replay_idx=[index[ex[i].id] for i in sample]
            replay=[(token[index[ex[i].id]],ex[i].label) for i in sample]
            for name,edata,indexed,td in [('sst-replay-s17',replay,replay_idx,targets),
                    ('imdb-transfer-s17',ext,list(range(len(ext))),aux_targets)]:
                rec=dict(name=name,arm=name.rsplit('-s',1)[0],seed=f['seed'],status='running',
                         parameters=f['parameters'],continued_from=f['bundle'])
                attempts.append(rec)
                put_json(a.out/'amendment-attempts.json',attempts)
                t0=time.monotonic(); history=[]
                try:
                    m,_,_=load_bundle(a.out/f['bundle'])
                    _,h=init(cfg,f['seed'])
                    old_head=a.out/'runs'/f['name']/(f['phase']+'-feature-head.safetensors')
                    h.load_state_dict(load_file(str(old_head),device='cpu'))
                    kw=dict(heads=h,name=name,types=types,val=internal,a=a,cfg=cfg,seed=f['seed'],deadline=deadline,
                            history=history,lineage=f['bundle'])
                    pre=fit_phase(m,mode='transfer',phase='transfer',epochs=acfg['transfer_epochs'],data=edata,
                                  indices=indexed,targets=td,aux_weight=acfg['feature_weight'],**kw)
                    m,_,_=load_bundle(a.out/pre['bundle'])
                    h.load_state_dict(load_file(str(a.out/'runs'/name/'transfer-feature-head.safetensors'),device='cpu'))
                    post=fit_phase(m,mode='feature',phase='root',epochs=acfg['root_epochs'],data=root_data,
                                   indices=root_idx,targets=targets,**kw)
                    rec.update(max((pre,post),key=rec_rank),status='complete',updates=sum(r['updates'] for r in history),
                               training_seconds=sum(r['training_seconds'] for r in history))
                except Exception as exc:
                    rec.update(status='failed',error=f'{type(exc).__name__}: {exc}')
                    raise
                finally:
                    rec['wall_seconds']=time.monotonic()-t0
                    put_json(a.out/'amendment-attempts.json',attempts)
        except (OSError,ValueError,TimeoutError) as exc:
            decision['failure']=f'{type(exc).__name__}: {exc}'
            print('optional extension stopped:',decision['failure'],flush=True)
        complete=[r for r in attempts if r['status']=='complete']
        if complete:
            data=list(zip(teacher_tokens(tok,dev,cfg['max_length']),[r.label for r in dev]))
            for r in complete:
                m,_,_=load_bundle(a.out/r['bundle'])
                if evaluate(m,internal,cfg['batch'])!=r['internal']:
                    raise ValueError('Continuation reload changed internal predictions')
                devs[r['name']]=evaluate(m,data,cfg['batch'])
            print('extension dev:',json.dumps(devs),flush=True)
        if len(complete)==2:
            candidate=max(complete,key=lambda r:(devs[r['name']]['accuracy'],devs[r['name']]['macro_f1'],*rec_rank(r)))
            if devs[candidate['name']]['accuracy']>high:
                decision['continuation_advanced']=candidate['name']
                primary['continuation']=dict(record=candidate,bundle_sha256=hashes(a.out/candidate['bundle']))
    put_json(a.out/'amendment-attempts.json',attempts)
    put_json(a.out/'amendment-dev.json',devs)
    put_json(a.out/'amendment-decision.json',decision)
    final=dict(core,primary=primary,core_freeze_sha256=sha256(a.out/'freeze.json'),
               evaluation_frozen_at_utc=utc(),amendment_source_sha256=sha256(Path(__file__)),
               amendment_reports={n:sha256(a.out/n) for n in ('amendment.json','amendment-code-lock.json','amendment-decision.json',
               'amendment-attempts.json','amendment-dev.json','aux-features.json') if (a.out/n).exists()},
               amendment_elapsed_seconds=time.monotonic()-start,amendment_rss_mib=rss_mb())
    path=a.out/'evaluation-freeze.json'; put_json(path,final)
    print('evaluation freeze',sha256(path),flush=True)


def secondary(a,cfg):
    start=time.monotonic()
    core=validate_core(a)
    path=a.out/'evaluation-freeze.json'
    f=get_json(path)
    if (f['core_freeze_sha256']!=sha256(a.out/'freeze.json') or f['amendment_source_sha256']!=sha256(Path(__file__))
        or any(sha256(a.out/n)!=h for n,h in f['amendment_reports'].items())
        or any(f['primary'].get(k)!=v for k,v in core['primary'].items())):
        raise ValueError('Evaluation freeze changed')
    models={}
    for arm,r in f['primary'].items():
        b=a.out/r['record']['bundle']
        if hashes(b)!=r['bundle_sha256']:
            raise ValueError('Student changed after final freeze')
        models[arm]=load_bundle(b)
    with (a.out/'secondary-opened.json').open('x') as out:
        json.dump(dict(freeze_sha256=sha256(path),opened_at_utc=utc()),out)
    fetch_files(a.data/'sst',SOURCE,{k:v for k,v in HASHES.items() if k.endswith('.test')})
    rows=load_split(a.data/'sst','test'); labels=[r.label for r in rows]
    pred={k:student_predict(m,list(zip(teacher_tokens(t,rows,cfg['max_length']),labels)),cfg['batch'])
          for k,(m,t,_) in models.items()}
    comparisons=[('feature','ce'),('feature','logit'),('logit','ce')]
    if 'continuation' in models:
        comparisons.extend([('continuation','feature'),('continuation','ce')])
    result=dict(freeze_sha256=sha256(path),metrics={k:summary(labels,p) for k,p in pred.items()},
                paired={f'{x}_minus_{y}':paired(labels,pred[x],pred[y],cfg) for x,y in comparisons},
                historical_original_train_test_duplicate_groups=2,known_test=True,elapsed_seconds=time.monotonic()-start,
                rss_mib=rss_mb())
    put_json(a.out/'secondary.json',result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['amend','secondary'])
    parser.add_argument('--config',type=Path,default=Path('configs/repr-prespecified.json'))
    parser.add_argument('--aux-config',type=Path,default=Path('configs/repr-auxiliary.json'))
    parser.add_argument('--imdb',type=Path)
    for name in ('data','out','teacher'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args(); cfg=get_json(a.config); cpu(cfg['threads'])
    (amend if a.action=='amend' else secondary)(a,cfg)


if __name__=='__main__':main()
