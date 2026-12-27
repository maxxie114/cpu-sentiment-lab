"""Matched human-gold vs pretrained-teacher KL targets on binary train-tree phrases."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from . import composition_data as tree
from . import phrase_target_data as phrase
from . import instance_transfer as hardened
from .data import Row,sha256
from .kd_cache import ASSETS,REVISION,digest,teacher_tokens,verify_assets
from .model import load_bundle
from .repr_data import inputs
from .repr_model import distill_loss
from .repr_train import evaluate
from .scratch_data import key
from .scratch_plus import hashes,tensor_batch
from .util import cpu,get_json,put_json,rss_mb,seed_all

CONFIG_HASH='a66f767995359943671447f59b05e7ce74e8378ec16cfaaa38cd3107f47bf7e8'
PHRASE_SOURCE='5de596555acc3a57fe6e0f6ebe0e001d729e64b4ac03e02ce0c577c4e2f427e8'
SELECTION_AUDIT='98d494e1d401a4420bf7442acfc319e93cced05aefd31990891a9eaa6a2156ba'
SELECTION_HASH='79c423bfda8fad651e27d6bd1f5136106909dc34934e8f9071b19b3318a972e7'
TEACHER_HASH='7e7c37c68f71b5b7bbc3f977f169ae583647b835048b79ad072dfbf76e3ce0bf'
TEACHER_META='30c111e448075121fe698ff83059463063e22a2c2a53d2a1371db9d40b595e0d'
ROOTS_HASH='08d2ad34e3724079286765e281afd57247342751002cb8cb7a882126a68b43e4'
ANCHOR_HASH='9996906496b6cb7c9b488b659f6dd3f5cdb16242f9a1b7d7ebe0bb5c55466b98'
COMPOSITION_FREEZE='c97c030c981bd1ac7c8041d3a466252a8dc9c381678b0236f046806b99604523'
PRIOR_FREEZE='703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f'


def target_losses(logits,labels,teacher,cfg):
    if logits.shape!=teacher.shape or logits.ndim!=2 or logits.shape[1]!=2 or labels.shape!=(len(logits),):raise ValueError('Target batch shape mismatch')
    if bool(((labels!=0)&(labels!=1)).any()):raise ValueError('Only binary gold train labels allowed')
    sign=labels.float()*2-1;half=cfg['gold_target_margin']/2
    gold=torch.stack((-sign*half,sign*half),dim=1)
    return distill_loss(logits,gold,cfg),distill_loss(logits,teacher,cfg)


def plan(seed,nphrases,nroots,cfg):
    rng=np.random.default_rng(seed);order=rng.permutation(nphrases).tolist();b=cfg['phrases_per_batch']
    n=(nphrases+b-1)//b;need=n*cfg['roots_per_batch']
    if need>nroots:raise ValueError('Insufficient root replay rows')
    roots=rng.permutation(nroots)[:need].tolist()
    return [dict(phrases=order[i*b:(i+1)*b],roots=roots[i*cfg['roots_per_batch']:(i+1)*cfg['roots_per_batch']]) for i in range(n)]


def output_guard(a):
    out=a.out.resolve()
    for p in [a.data,a.base,a.tree_a.parent,a.control,a.teacher,Path('/agent/workspace/recovery/phrase-run'),
              Path('/agent/workspace/recovery/composition-run-v2'),Path('/agent/workspace/recovery/replicate-run')]:
        p=p.resolve()
        if out==p or out in p.parents or p in out.parents:raise ValueError('Output overlaps prior artifacts or data')


def setup(a):
    output_guard(a)
    if a.config.is_symlink() or sha256(a.config)!=CONFIG_HASH:raise ValueError('Phrase config mismatch')
    if sha256(Path(__file__).with_name('phrase_target_data.py'))!=PHRASE_SOURCE:raise ValueError('Phrase selection source changed')
    if sha256(a.out/'phrase-selection-audit.json')!=SELECTION_AUDIT:raise ValueError('Phrase selection audit changed')
    if sha256(a.out/'teacher.safetensors')!=TEACHER_HASH or sha256(a.out/'teacher.json')!=TEACHER_META:raise ValueError('Teacher target cache changed')
    if sha256(a.control/'freeze.json')!=PRIOR_FREEZE:raise ValueError('Prior self-anchor freeze changed')
    if sha256(Path('/agent/workspace/recovery/composition-run-v2/freeze.json'))!=COMPOSITION_FREEZE:raise ValueError('Source composition freeze changed')
    if a.teacher.resolve()!=Path('/agent/workspace/recovery/teacher').resolve() or a.teacher.is_symlink():raise ValueError('Unexpected teacher asset directory')
    tree.exact_entries(a.teacher,set(ASSETS));verify_assets(a.teacher)
    rows,audit=phrase.prepare(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    if not audit['feasible'] or audit['selected_sha256']!=SELECTION_HASH or get_json(a.out/'phrase-selection-audit.json')!=audit:
        raise ValueError('Phrase selection/audit mismatch')
    if len(rows)!=1206 or CounterLabels(rows)!=(603,603):raise ValueError('Unexpected balanced train phrase cohort')
    cfg=get_json(a.config);prior=get_json(a.prior);_,roots,internal,dev,_,_=inputs(a.data,prior)
    if hardened.row_digest(roots)!=ROOTS_HASH:raise ValueError('Historical root identity changed')
    if {key(r.text) for r in roots}&{key(r.text) for r in rows}:raise ValueError('Phrase/replay root overlap')
    model,tok,_=load_bundle(a.base);del model
    phrases=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]))
    rootdata=list(zip(teacher_tokens(tok,roots,64),[r.label for r in roots]))
    valid=list(zip(teacher_tokens(tok,internal,64),[r.label for r in internal]))
    ai=get_json(a.out/'anchor.json')
    if sha256(a.out/'anchor.safetensors')!=ANCHOR_HASH or ai.get('sha256')!=ANCHOR_HASH or ai.get('rows_sha256')!=ROOTS_HASH or ai.get('source')!=tree.BASE_HASHES['model.safetensors']:
        raise ValueError('Seed201 anchor changed')
    ti=get_json(a.out/'teacher.json')
    if ti.get('sha256')!=TEACHER_HASH or ti.get('selected_sha256')!=SELECTION_HASH or ti.get('teacher_revision')!=REVISION or ti.get('teacher_assets')!=ASSETS or ti.get('shape')!=[1206,2] or ti.get('teacher_gold_disagree')!=14:
        raise ValueError('Teacher cache provenance mismatch')
    return cfg,rows,roots,internal,dev,phrases,rootdata,valid


def CounterLabels(rows):return (sum(r.label==0 for r in rows),sum(r.label==1 for r in rows))


def source_hashes():
    root=Path(__file__).parent
    names=('phrase_target_train.py','phrase_target_data.py','composition_data.py','instance_transfer.py','data.py','kd_cache.py','model.py',
           'repr_data.py','repr_model.py','repr_train.py','scratch_data.py','scratch_plus.py','util.py','kd.py','research_ordinal.py','research_tree_audit.py')
    return {n:sha256(root/n) for n in names}


def lock(a,cfg,rows,roots,internal):
    plans={str(s):digest(plan(s,len(rows),len(roots),cfg)) for s in cfg['seeds']}
    ident=dict(config_sha256=CONFIG_HASH,prior_sha256=sha256(a.prior),code=source_hashes(),runtime=hardened.runtime(),
               candidate=tree.BASE_HASHES,tree_sha256=list(tree.TREE_HASHES),phrase_audit_sha256=SELECTION_AUDIT,phrase_selection_sha256=SELECTION_HASH,
               root_sha256=hardened.row_digest(roots),internal_sha256=hardened.row_digest(internal),
               train_data={str(p.relative_to(a.data)):sha256(p) for p in sorted(a.data.rglob('*')) if p.is_file()},
               source_composition_freeze=COMPOSITION_FREEZE,prior_control_freeze=PRIOR_FREEZE,anchor_sha256=ANCHOR_HASH,
               teacher_cache_sha256=TEACHER_HASH,teacher_meta_sha256=TEACHER_META,teacher_weights_sha256=ASSETS['model.safetensors'],
               batch_plan_sha256=plans,binary_primary=True,pretrained_teacher_disclosed=True,original_test_opened=False,
               dev_scope='dev texts and labels read for historical exclusion; dev scores not used before freeze')
    p=a.out/'lock.json'
    if p.exists():
        if get_json(p)!=ident:raise ValueError('Phrase study source/data/runtime lock changed')
    else:put_json(p,ident)
    return ident


def fit(a):
    hardened.ensure_fit_allowed(a.out);cfg,rows,roots,internal,_,phrases,rootdata,valid=setup(a);l=lock(a,cfg,rows,roots,internal)
    allowed={f'{arm}-{seed}' for seed in cfg['seeds'] for arm in cfg['arms']};folder=a.out/'arms'
    if folder.exists() and not {p.name for p in folder.iterdir()}<=allowed:raise ValueError('Unexpected arm entry')
    anchor=load_file(str(a.out/'anchor.safetensors'))['logits'];teacher=load_file(str(a.out/'teacher.safetensors'))['logits']
    if tuple(anchor.shape)!=(len(roots),2) or tuple(teacher.shape)!=(len(rows),2) or not torch.isfinite(anchor).all() or not torch.isfinite(teacher).all():raise ValueError('Invalid target cache')
    if int((teacher.argmax(1)!=torch.tensor([r.label for r in rows])).sum())!=14:raise ValueError('Teacher audit mismatch')
    lhash=sha256(a.out/'lock.json')
    for seed in cfg['seeds']:
      steps=plan(seed,len(rows),len(roots),cfg);ph=l['batch_plan_sha256'][str(seed)]
      if digest(steps)!=ph:raise ValueError('Batch plan changed')
      for arm in cfg['arms']:
        d=folder/f'{arm}-{seed}';d.mkdir(parents=True,exist_ok=True);done=d/'done.json';cp=d/'checkpoints'
        if done.exists():hardened.validate_done(d,arm,seed,lhash,ph,len(steps));print('skip complete',arm,seed,flush=True);continue
        seed_all(seed);model,_,meta=load_bundle(a.base);model.train();opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
        start=0;spent=0.;sums=[0.,0.,0.];trace=[];state,_=hardened.load_latest_checkpoint(cp,arm,seed,lhash,ph,len(steps))
        if state is not None:
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.random.set_rng_state(state['rng'])
            start=state['next_batch'];spent=state['seconds'];sums=state['sums'];trace=state['rng_trace'];print('resume',arm,seed,start,flush=True)
        t0=time.monotonic()
        for j,step in enumerate(steps):
            if j<start:continue
            pi,ri=step['phrases'],step['roots'];items=[phrases[k] for k in pi]+[rootdata[k] for k in ri];n=len(pi)
            x,mask,y=tensor_batch(items,list(range(len(items))));trace.append(hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest())
            opt.zero_grad(set_to_none=True);z=model(x,mask);pz,rz=z[:n],z[n:];py,ry=y[:n],y[n:]
            hard=F.cross_entropy(rz,ry,label_smoothing=cfg['label_smoothing']);kl=distill_loss(rz,anchor[ri],cfg)
            root=(1-cfg['anchor_weight'])*hard+cfg['anchor_weight']*kl
            gold,teach=target_losses(pz,py,teacher[pi],cfg)
            target=(1.0 if arm=='gold' else 0.0)*gold+(1.0 if arm=='teacher' else 0.0)*teach
            loss=root+cfg['phrase_weight']*target
            if not torch.isfinite(loss):raise ValueError('Non-finite phrase target loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            if not torch.isfinite(norm):raise ValueError('Non-finite gradient')
            opt.step()
            for k,v in enumerate((root,gold,teach)):sums[k]+=float(v.detach())
            if (j+1)%cfg['checkpoint_every']==0 or j+1==len(steps):
                hardened.write_checkpoint(cp,dict(arm=arm,seed=seed,lock_sha256=lhash,plan_sha256=ph,total_updates=len(steps),
                  next_batch=j+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),rng_trace=trace,
                  seconds=spent+time.monotonic()-t0,sums=sums));print(arm,seed,'batch',j+1,'/',len(steps),flush=True)
        scores=evaluate(model,valid,96)
        meta=dict(meta,research=dict(stage='adaptive binary gold-versus-pretrained-teacher train phrases',arm=arm,seed=seed,
             base_weights_sha256=tree.BASE_HASHES['model.safetensors'],lineage='random-init; inherited pretrained SST2 DistilBERT and WordPiece'))
        hardened.install_bundle(d,model,a.base,meta,start,len(steps));state,ch=hardened.load_latest_checkpoint(cp,arm,seed,lhash,ph,len(steps))
        if state is None or state['next_batch']!=len(steps):raise ValueError('Missing final checkpoint')
        result=dict(arm=arm,seed=seed,lock_sha256=lhash,plan_sha256=ph,updates=len(steps),internal=scores,checkpoint_sha256=ch,
                    rng_trace=trace,loss_components=[v/len(steps) for v in sums],seconds=spent+time.monotonic()-t0,
                    peak_process_rss_mib=rss_mb(),bundle_sha256=hashes(d/'bundle'))
        put_json(done,result);print('complete',arm,seed,'internal',scores['accuracy'],flush=True)


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():raise ValueError('Already frozen or dev opened')
    cfg,rows,roots,internal,*_=setup(a);l=lock(a,cfg,rows,roots,internal);lh=sha256(a.out/'lock.json')
    expected={f'{arm}-{seed}' for seed in cfg['seeds'] for arm in cfg['arms']}
    if {p.name for p in (a.out/'arms').iterdir()}!=expected:raise ValueError('Wrong arm inventory')
    records=[]
    for seed in cfg['seeds']:
        steps=plan(seed,len(rows),len(roots),cfg);pair=[]
        for arm in cfg['arms']:pair.append(hardened.validate_done(a.out/'arms'/f'{arm}-{seed}',arm,seed,lh,l['batch_plan_sha256'][str(seed)],len(steps)))
        if pair[0]['rng_trace']!=pair[1]['rng_trace']:raise ValueError('Paired dropout RNG traces differ')
        records.extend(pair)
    candidates=[r for r in records if r['arm']=='gold'];pick=sorted(candidates,key=lambda x:(-x['internal']['accuracy'],x['internal']['loss'],x['seed']))[0]
    put_json(a.out/'freeze.json',dict(lock_sha256=lh,arms=records,exploratory_nominee=dict(arm='gold',seed=pick['seed']),
      rule='reused train-internal accuracy then loss then seed',independent_evaluation_nominee='unchanged seed201',
      primary='binary reused-dev gold-minus-teacher mean',original_test_opened=False,adaptive_after_prior_dev=True))
    print('freeze',sha256(a.out/'freeze.json'),'nominee',pick['seed'],flush=True)


def dev(a):
    if not (a.out/'freeze.json').exists():raise ValueError('Freeze required before dev scoring')
    cfg,trainrows,roots,internal,rows,*_=setup(a);l=lock(a,cfg,trainrows,roots,internal);f=get_json(a.out/'freeze.json');fh=sha256(a.out/'freeze.json')
    if f['lock_sha256']!=sha256(a.out/'lock.json'):raise ValueError('Freeze/lock mismatch')
    expected={f'{arm}-{seed}' for seed in cfg['seeds'] for arm in cfg['arms']}
    if len(f['arms'])!=len(expected) or {f"{r['arm']}-{r['seed']}" for r in f['arms']}!=expected:raise ValueError('Frozen identities changed')
    for r in f['arms']:
        d=a.out/'arms'/f"{r['arm']}-{r['seed']}";n=len(plan(r['seed'],len(trainrows),len(roots),cfg))
        current=hardened.validate_done(d,r['arm'],r['seed'],f['lock_sha256'],l['batch_plan_sha256'][str(r['seed'])],n)
        if current!=r or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Current arm differs from freeze')
    dh=hardened.row_digest(rows);marker=dict(freeze_sha256=fh,dev_rows_sha256=dh,split='original repeatedly reused SST development',original_test_opened=False)
    mp=a.out/'dev-opened.json'
    if mp.exists():
        if get_json(mp)!=marker:raise ValueError('Dev marker mismatch')
    else:put_json(mp,marker)
    _,tok,_=load_bundle(a.base);samples=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows])
    vals={r['arm']+'-'+str(r['seed']):hardened.prediction_file(a,r,samples,dh) for r in f['arms']}
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))};gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups)
    pairs=[];diffs=[]
    for seed in cfg['seeds']:
        t=np.array(vals[f'gold-{seed}']['predictions'])==gold;c=np.array(vals[f'teacher-{seed}']['predictions'])==gold
        d=t.astype(float)-c.astype(float);diffs.append(d);pairs.append(dict(seed=seed,gold_minus_teacher=float(d.mean()),corrected=int((d>0).sum()),newly_wrong=int((d<0).sum())))
    mean=np.mean(np.stack(diffs),axis=0);sums=np.bincount(gid,weights=mean,minlength=ng);counts=np.bincount(gid,minlength=ng)
    rng=np.random.default_rng(cfg['bootstrap_seed']);boot=[]
    for _ in range(cfg['bootstrap_replicates']):
        ix=rng.integers(0,ng,size=ng);boot.append(sums[ix].sum()/counts[ix].sum())
    report=dict(freeze_sha256=fh,adaptive_after_prior_dev=True,split=marker['split'],primary='binary accuracy',
      results={k:{x:y for x,y in v.items() if x!='predictions'} for k,v in vals.items()},paired=pairs,
      primary_mean_gold_minus_teacher=float(mean.mean()),paired_group_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
      caveat='Both target confidence and direction can change; two fixed continuation seeds share one trained base and reused dev.',original_test_opened=False)
    p=a.out/'report.json'
    if p.exists():
        if get_json(p)!=report:raise ValueError('Existing report differs')
    else:put_json(p,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','freeze','dev'])
    for n in ('data','base','tree-a','tree-b','out','prior','control','teacher','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1);output_guard(a)
    with hardened.writer(a.out):{'fit':fit,'freeze':freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
