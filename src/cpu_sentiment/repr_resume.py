"""Resume the locked core study at run boundaries after a session time limit."""
import argparse,json,time
from pathlib import Path
from safetensors.torch import load_file
import numpy as np
import torch
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_data import inputs,Targets,bind,shards,binary_read
from .repr_model import read_tokenizer
from .repr_train import fit_phase,evaluate,init,lock_inputs,rec_rank,utc
from .scratch_plus import hashes
from .util import cpu,get_json,put_json,rss_mb


def go(a,cfg):
    begin=time.monotonic()
    if any((a.out/n).exists() for n in ('dev.json','freeze.json','secondary-opened.json')) or list(a.data.rglob('*.test')):
        raise ValueError('Expected unfinished pre-dev core run')
    lock=get_json(a.out/'study-lock.json')
    interruption=get_json(a.out/'interruption.json')
    if lock['inputs']!=lock_inputs(a.config,a.aux_config):raise ValueError('Core sources changed')
    if interruption['resume_source_sha256']!=sha256(Path(__file__)):raise ValueError('Resume source changed')
    feat=get_json(a.out/'features.json'); folder=a.out/'training-features'
    deadline=begin+cfg['budget_seconds']-feat['elapsed_seconds']-interruption['charged_core_wall_seconds']-90
    if sha256(folder/'manifest.json')!=feat['manifest_sha256']:raise ValueError('Cache changed')
    plan=lock['allocation']; tok=read_tokenizer(a.teacher)
    ex,roots,val,dev,rows,_=inputs(a.data,cfg); seq=teacher_tokens(tok,rows,cfg['max_length'])
    targets=Targets(shards(folder,bind(rows,seq,feat['tokenization'],cfg),seq,cfg),cfg['shard_rows'],cfg['feature_width'])
    types=torch.from_numpy(binary_read(a.out/'type-features.npy',feat['type_sha256'],
                (cfg['arch']['vocab_size'],cfg['arch']['width']),np.float16).copy())
    ids={r.id:i for i,r in enumerate(rows)}
    data=lambda rs:[(seq[ids[r.id]],r.label) for r in rs]
    vd=list(zip(teacher_tokens(tok,val,cfg['max_length']),[r.label for r in val]))
    attempts=get_json(a.out/'attempts.json')
    finished={r['name']:r for r in attempts if r['status']=='complete'}
    if not set(('feature-s17','ce-s17','logit-s17','feature-s29')).issubset(finished):
        raise ValueError('Expected first four runs to be complete')
    if 'ce-s29' not in finished:
        stalled=[r for r in attempts if r['name']=='ce-s29' and r['status']!='complete']
        if stalled:
            for r in stalled:r.update(status='interrupted', error='Session time limit; full charged wall time preserved')
            old=a.out/'runs'/'ce-s29'
            if old.exists():old.rename(a.out/'runs'/'ce-s29-interrupted')
        seed=29; name='ce-s29'; mode='ce'
        rec=dict(arm=mode,seed=seed,name=name,status='running',restart_at_run_boundary=True)
        attempts.append(rec); put_json(a.out/'attempts.json',attempts)
        history=[]; started=time.monotonic()
        try:
            m,h=init(cfg,seed); rec['parameters']=sum(p.numel() for p in m.parameters())
            kw=dict(heads=h,mode=mode,name=name,targets=targets,types=types,val=vd,a=a,cfg=cfg,
                    seed=seed,deadline=deadline,history=history)
            pre=fit_phase(m,phase='expanded',epochs=plan['expanded_epochs'],data=data(ex),indices=[ids[r.id] for r in ex],**kw)
            m,_,_=load_bundle(a.out/pre['bundle'])
            post=fit_phase(m,phase='root',epochs=plan['root_epochs'],data=data(roots),indices=[ids[r.id] for r in roots],**kw)
            rec.update(max((pre,post),key=rec_rank), status='complete',updates=sum(r['updates'] for r in history),
                       training_seconds=sum(r['training_seconds'] for r in history)); finished[name]=rec
        except Exception as exc:
            rec.update(status='failed',error=f'{type(exc).__name__}: {exc}'); raise
        finally:
            rec['wall_seconds']=time.monotonic()-started; put_json(a.out/'attempts.json',attempts)
    # The predeclared original internal gate is closed; the separately locked dev amendment follows.
    f=finished['feature-s17']; acfg=get_json(a.aux_config); remaining=deadline-time.monotonic()
    if f['internal']['accuracy']<acfg['enabled_if_internal_below']:raise ValueError('Unexpected original gate state')
    projected=300+lock['probe']['feature']['estimated_expanded_seconds']*(
          2*acfg['transfer_epochs']*acfg['max_snippets']/len(ex)+4*len(roots)/len(ex)*1.85)*1.20
    put_json(a.out/'aux-decision.json',dict(eligible=False,remaining_seconds=remaining,projected_seconds=projected,
             feature_internal=f['internal']['accuracy'],rule=acfg))
    final_dev=list(zip(teacher_tokens(tok,dev,cfg['max_length']),[r.label for r in dev])); dev_results={}
    for name,r in finished.items():
        m,_,_=load_bundle(a.out/r['bundle'])
        if evaluate(m,vd,cfg['batch'])!=r['internal']:raise ValueError('Internal reload mismatch')
        dev_results[name]=evaluate(m,final_dev,cfg['batch'])
    put_json(a.out/'dev.json',dev_results)
    primary={arm:dict(record=finished[f'{arm}-s17'],bundle_sha256=hashes(a.out/finished[f'{arm}-s17']['bundle']))
             for arm in ('feature','ce','logit')}
    total=interruption['charged_core_wall_seconds']+(time.monotonic()-begin)
    freeze=dict(inputs=lock_inputs(a.config,a.aux_config),frozen_at_utc=utc(),primary=primary,elapsed_seconds=total,
        student_update_seconds=sum(r['training_seconds'] for r in finished.values()),student_runs_seconds=total,
        rss_mib=max(rss_mb(),interruption['rss_mib']),resume_source_sha256=sha256(Path(__file__)),
        hashed_reports={n:sha256(a.out/n) for n in ('feature-lock.json','teacher-throughput.json','features.json',
          'study-lock.json','attempts.json','dev.json','aux-decision.json','interruption.json')})
    put_json(a.out/'freeze.json',freeze)
    print('core freeze',sha256(a.out/'freeze.json'),'dev',json.dumps(dev_results),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/repr-prespecified.json'))
    p.add_argument('--aux-config',type=Path,default=Path('configs/repr-auxiliary.json'))
    for n in ('data','out','teacher'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args(); cfg=get_json(a.config); cpu(cfg['threads']); go(a,cfg)


if __name__=='__main__':main()
