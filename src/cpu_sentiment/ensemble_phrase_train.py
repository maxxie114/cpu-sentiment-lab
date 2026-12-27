"""Adaptive four-source target mixture versus frozen single-teacher controls."""
import argparse,hashlib,json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from . import ensemble_phrase_cache as cache
from . import phrase_target_train as prior
from .data import sha256
from .kd_cache import digest,teacher_tokens
from .model import load_bundle
from .repr_model import distill_loss
from .repr_train import evaluate
from .scratch_data import key
from .scratch_plus import hashes,tensor_batch
from .util import cpu,get_json,put_json,rss_mb,seed_all

OLD=Path('/agent/workspace/recovery/phrase-run-v2')
OLD_FREEZE='623f2fdb44ea64f189576df9e2c0308023f6cf0a8cf475299f40676dfdeb1c1a'
MIX_HASH='40549ad4360ec1baa62e2295abd3c65e9aec6f1363b84eefa40b6dfea41c466d'
MIX_META='f69f23f90b0528d9f4b330dbacda21ef35acb6bc3206c0491d019ef6a301e30f'
CACHE_SOURCE='5c78821295030439645539df336a8fcbe59cd0702214e51eaccee86fcaf9e203'


def controls(a,cfg,rows,roots):
    if sha256(OLD/'freeze.json')!=OLD_FREEZE:raise ValueError('Historical phrase freeze changed')
    f=get_json(OLD/'freeze.json');l=get_json(OLD/'lock.json')
    if f['lock_sha256']!=sha256(OLD/'lock.json'):raise ValueError('Historical phrase freeze/lock mismatch')
    for name,value in [('config_sha256',prior.CONFIG_HASH),('phrase_selection_sha256',prior.SELECTION_HASH),
                       ('root_sha256',prior.ROOTS_HASH),('teacher_cache_sha256',prior.TEACHER_HASH),('anchor_sha256',prior.ANCHOR_HASH)]:
        if l.get(name)!=value:raise ValueError('Prior control identity mismatch: '+name)
    result={}
    for seed in cfg['seeds']:
        ph=digest(prior.plan(seed,len(rows),len(roots),cfg))
        if l['batch_plan_sha256'][str(seed)]!=ph:raise ValueError('Prior batch plan mismatch')
        rec=next(r for r in f['arms'] if r['arm']=='teacher' and r['seed']==seed)
        d=OLD/'arms'/f'teacher-{seed}';current=prior.hardened.validate_done(d,'teacher',seed,f['lock_sha256'],ph,len(prior.plan(seed,len(rows),len(roots),cfg)))
        if current!=rec:raise ValueError('Prior frozen control record changed')
        pp=OLD/'dev'/f'teacher-{seed}'/'prediction.json';side=pp.parent/'sha256.txt'
        if side.read_text().strip()!=sha256(pp) or get_json(pp)['model_sha256']!=rec['bundle_sha256']['model.safetensors']:
            raise ValueError('Prior prediction cache changed')
        result[str(seed)]=dict(done=rec,prediction_sha256=sha256(pp))
    return result


def setup(a):
    out=a.out.resolve()
    for p in (OLD,Path('/agent/workspace/recovery/phrase-run'),a.data,a.base,a.tree_a.parent,a.control,a.teacher,a.incumbent,a.pretext):
        p=p.resolve()
        if out==p or out in p.parents or p in out.parents:raise ValueError('Output overlaps prior study or inputs')
    cfg,rows,roots,internal,dev,phrase,rootdata,valid=prior.setup(a)
    if sha256(a.out/'ensemble.safetensors')!=MIX_HASH or sha256(a.out/'ensemble.json')!=MIX_META:
        raise ValueError('Fixed mixture cache changed')
    if sha256(Path(__file__).with_name('ensemble_phrase_cache.py'))!=CACHE_SOURCE:raise ValueError('Mixture cache source changed')
    info=get_json(a.out/'ensemble.json')
    if info['selected_sha256']!=prior.SELECTION_HASH or info['shape']!=[1206,2] or info['source_order']!=['distilbert','seed201','incumbent','pretext'] or info['weights']!=[.25]*4:
        raise ValueError('Mixture identity mismatch')
    for folder,name in [(a.base,'seed201'),(a.incumbent,'incumbent'),(a.pretext,'pretext')]:cache.verify_source(folder,cache.BASE_HASHES[name])
    if sha256(a.incumbent/'source-archive.zip')!=cache.ARCHIVES['incumbent'] or sha256(a.pretext/'source-archive.zip')!=cache.ARCHIVES['pretext']:
        raise ValueError('Teacher source archive changed')
    checked=controls(a,cfg,rows,roots)
    return cfg,rows,roots,internal,dev,phrase,rootdata,valid,checked


def lock(a,cfg,rows,roots,internal,checked):
    sources=prior.source_hashes();sources.update({'ensemble_phrase_train.py':sha256(Path(__file__)),
       'ensemble_phrase_cache.py':sha256(Path(__file__).with_name('ensemble_phrase_cache.py'))})
    ident=dict(protocol='equal fixed four-source probabilities vs existing teacher control',config_sha256=prior.CONFIG_HASH,
       code=sources,runtime=prior.hardened.runtime(),candidate=cache.BASE_HASHES['seed201'],source_models=cache.BASE_HASHES,
       source_archives=cache.ARCHIVES,selection_sha256=prior.SELECTION_HASH,root_sha256=prior.hardened.row_digest(roots),
       internal_sha256=prior.hardened.row_digest(internal),anchor_sha256=prior.ANCHOR_HASH,
       original_teacher_sha256=prior.TEACHER_HASH,mixture_sha256=MIX_HASH,mixture_meta_sha256=MIX_META,
       old_freeze_sha256=OLD_FREEZE,control_evidence=checked,
       batch_plan_sha256={str(s):digest(prior.plan(s,len(rows),len(roots),cfg)) for s in cfg['seeds']},
       weights=[.25]*4,temperature=2.5,margin_cap=5.,original_test_opened=False,
       note='Role-fixed mixture targets; source selection adaptive to historical work, dev inputs used for prior exclusion')
    p=a.out/'lock.json'
    if p.exists():
        if get_json(p)!=ident:raise ValueError('Mixture study lock changed')
    else:put_json(p,ident)
    return ident


def mixture_phrase_loss(logits,labels,target,cfg):
    gold,blended=prior.target_losses(logits,labels,target,cfg)
    return 0.0*gold+1.0*blended,gold,blended


def fit(a):
    prior.hardened.ensure_fit_allowed(a.out)
    cfg,rows,roots,internal,_,phrases,rootdata,valid,checked=setup(a);l=lock(a,cfg,rows,roots,internal,checked)
    folder=a.out/'arms';expected={f'ensemble-{s}' for s in cfg['seeds']}
    if folder.exists() and not {p.name for p in folder.iterdir()}<=expected:raise ValueError('Unexpected arm entry')
    anchor=load_file(str(a.out/'anchor.safetensors'))['logits'];mixture=load_file(str(a.out/'ensemble.safetensors'))['logits']
    if tuple(anchor.shape)!=(len(roots),2) or tuple(mixture.shape)!=(len(rows),2) or not torch.isfinite(anchor).all() or not torch.isfinite(mixture).all():raise ValueError('Invalid target cache')
    lh=sha256(a.out/'lock.json')
    for seed in cfg['seeds']:
        steps=prior.plan(seed,len(rows),len(roots),cfg);ph=l['batch_plan_sha256'][str(seed)];name='ensemble'
        if digest(steps)!=ph:raise ValueError('Batch plan changed')
        d=folder/f'{name}-{seed}';d.mkdir(parents=True,exist_ok=True);done=d/'done.json';cp=d/'checkpoints'
        if done.exists():prior.hardened.validate_done(d,name,seed,lh,ph,len(steps));print('skip complete',name,seed,flush=True);continue
        seed_all(seed);model,_,meta=load_bundle(a.base);model.train();opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
        start=0;spent=0.;sums=[0.,0.,0.];trace=[];state,_=prior.hardened.load_latest_checkpoint(cp,name,seed,lh,ph,len(steps))
        if state is not None:
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.random.set_rng_state(state['rng'])
            start=state['next_batch'];spent=state['seconds'];sums=state['sums'];trace=state['rng_trace'];print('resume',name,seed,start,flush=True)
        t0=time.monotonic()
        for j,step in enumerate(steps):
            if j<start:continue
            pi,ri=step['phrases'],step['roots'];items=[phrases[k] for k in pi]+[rootdata[k] for k in ri];n=len(pi)
            x,mask,y=tensor_batch(items,list(range(len(items))));trace.append(hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest())
            opt.zero_grad(set_to_none=True);z=model(x,mask);pz,rz=z[:n],z[n:];py,ry=y[:n],y[n:]
            hard=F.cross_entropy(rz,ry,label_smoothing=cfg['label_smoothing']);kl=distill_loss(rz,anchor[ri],cfg)
            root=(1-cfg['anchor_weight'])*hard+cfg['anchor_weight']*kl
            target,gold,blended=mixture_phrase_loss(pz,py,mixture[pi],cfg)
            loss=root+cfg['phrase_weight']*target
            if not torch.isfinite(loss):raise ValueError('Non-finite mixture loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            if not torch.isfinite(norm):raise ValueError('Non-finite gradient')
            opt.step()
            for k,v in enumerate((root,gold,blended)):sums[k]+=float(v.detach())
            if (j+1)%cfg['checkpoint_every']==0 or j+1==len(steps):
                prior.hardened.write_checkpoint(cp,dict(arm=name,seed=seed,lock_sha256=lh,plan_sha256=ph,total_updates=len(steps),
                  next_batch=j+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),rng_trace=trace,
                  seconds=spent+time.monotonic()-t0,sums=sums));print(name,seed,'batch',j+1,'/',len(steps),flush=True)
        scores=evaluate(model,valid,96)
        meta=dict(meta,research=dict(stage='adaptive equal four-source soft-target train phrases',arm=name,seed=seed,
             base_weights_sha256=prior.tree.BASE_HASHES['model.safetensors'],lineage='random-init; inherited pretrained SST2 DistilBERT and WordPiece'))
        prior.hardened.install_bundle(d,model,a.base,meta,start,len(steps));state,ch=prior.hardened.load_latest_checkpoint(cp,name,seed,lh,ph,len(steps))
        if state is None or state['next_batch']!=len(steps):raise ValueError('Missing final checkpoint')
        result=dict(arm=name,seed=seed,lock_sha256=lh,plan_sha256=ph,updates=len(steps),internal=scores,checkpoint_sha256=ch,
                    rng_trace=trace,loss_components=[v/len(steps) for v in sums],seconds=spent+time.monotonic()-t0,
                    peak_process_rss_mib=rss_mb(),bundle_sha256=hashes(d/'bundle'))
        put_json(done,result);print('complete',name,seed,'internal',scores['accuracy'],flush=True)


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():raise ValueError('Already frozen or dev opened')
    cfg,rows,roots,internal,_,_,_,_,checked=setup(a);l=lock(a,cfg,rows,roots,internal,checked);lh=sha256(a.out/'lock.json')
    if {p.name for p in (a.out/'arms').iterdir()}!={f'ensemble-{s}' for s in cfg['seeds']}:raise ValueError('Wrong arm inventory')
    records=[]
    for seed in cfg['seeds']:
        n=len(prior.plan(seed,len(rows),len(roots),cfg));r=prior.hardened.validate_done(a.out/'arms'/f'ensemble-{seed}','ensemble',seed,lh,l['batch_plan_sha256'][str(seed)],n)
        if r['rng_trace']!=checked[str(seed)]['done']['rng_trace']:raise ValueError('Mixture/control dropout RNG traces differ')
        records.append(r)
    pick=sorted(records,key=lambda x:(-x['internal']['accuracy'],x['internal']['loss'],x['seed']))[0]
    put_json(a.out/'freeze.json',dict(lock_sha256=lh,arms=records,exploratory_nominee=dict(arm='ensemble',seed=pick['seed']),
       old_control_freeze=OLD_FREEZE,rule='reused train-internal accuracy then loss then seed',independent_evaluation_nominee='unchanged seed201',
       primary='binary reused-dev ensemble-target-minus-teacher-target mean',original_test_opened=False,adaptive_after_prior_dev=True))
    print('freeze',sha256(a.out/'freeze.json'),'nominee',pick['seed'],flush=True)


def dev(a):
    if not (a.out/'freeze.json').exists():raise ValueError('Freeze required before dev scoring')
    cfg,trainrows,roots,internal,rows,*tail=setup(a);checked=tail[-1];l=lock(a,cfg,trainrows,roots,internal,checked);f=get_json(a.out/'freeze.json');fh=sha256(a.out/'freeze.json')
    if f['lock_sha256']!=sha256(a.out/'lock.json') or len(f['arms'])!=2:raise ValueError('Freeze/lock mismatch')
    if {f"{r['arm']}-{r['seed']}" for r in f['arms']}!={f'ensemble-{s}' for s in cfg['seeds']}:raise ValueError('Frozen identities changed')
    for r in f['arms']:
        d=a.out/'arms'/f"ensemble-{r['seed']}";n=len(prior.plan(r['seed'],len(trainrows),len(roots),cfg))
        current=prior.hardened.validate_done(d,'ensemble',r['seed'],f['lock_sha256'],l['batch_plan_sha256'][str(r['seed'])],n)
        if current!=r or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Current arm differs from freeze')
    dh=prior.hardened.row_digest(rows);marker=dict(freeze_sha256=fh,dev_rows_sha256=dh,split='original repeatedly reused SST development',original_test_opened=False)
    mp=a.out/'dev-opened.json'
    if mp.exists():
        if get_json(mp)!=marker:raise ValueError('Dev marker mismatch')
    else:put_json(mp,marker)
    _,tok,_=load_bundle(a.base);samples=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows])
    vals={f"ensemble-{r['seed']}":prior.hardened.prediction_file(a,r,samples,dh) for r in f['arms']}
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))};gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups)
    pairs=[];diffs=[]
    for seed in cfg['seeds']:
        name=f'teacher-{seed}';p=OLD/'dev'/name/'prediction.json';control=get_json(p)
        if sha256(p)!=checked[str(seed)]['prediction_sha256'] or control['dev_rows_sha256']!=dh:raise ValueError('Prior control dev identity mismatch')
        vals[name]=control
        t=np.array(vals[f'ensemble-{seed}']['predictions'])==gold;c=np.array(control['predictions'])==gold
        d=t.astype(float)-c.astype(float);diffs.append(d);pairs.append(dict(seed=seed,ensemble_minus_teacher=float(d.mean()),corrected=int((d>0).sum()),newly_wrong=int((d<0).sum())))
    mean=np.mean(np.stack(diffs),axis=0);sums=np.bincount(gid,weights=mean,minlength=ng);counts=np.bincount(gid,minlength=ng)
    rng=np.random.default_rng(cfg['bootstrap_seed']);boot=[]
    for _ in range(cfg['bootstrap_replicates']):
        ix=rng.integers(0,ng,size=ng);boot.append(sums[ix].sum()/counts[ix].sum())
    report=dict(freeze_sha256=fh,old_control_freeze=OLD_FREEZE,adaptive_after_prior_dev=True,split=marker['split'],primary='binary accuracy',
      results={k:{x:y for x,y in v.items() if x!='predictions'} for k,v in vals.items()},paired=pairs,
      primary_mean_ensemble_minus_teacher=float(mean.mean()),paired_group_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
      caveat='Equal role-selected training targets; confidence and polarity vary, sources correlated, prior dev repeatedly reused; not independent validation.',original_test_opened=False)
    p=a.out/'report.json'
    if p.exists():
        if get_json(p)!=report:raise ValueError('Existing report differs')
    else:put_json(p,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','freeze','dev'])
    for n in ('data','base','tree-a','tree-b','out','prior','control','teacher','config','incumbent','pretext'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    with prior.hardened.writer(a.out):{'fit':fit,'freeze':freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
