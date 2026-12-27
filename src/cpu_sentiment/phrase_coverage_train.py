"""Matched 1205-phrase broad-source vs old-source binary gold continuations."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from . import phrase_coverage_cache as cache,phrase_target_train as old,composition_data as tree,instance_transfer as h
from .data import sha256
from .kd_cache import digest,teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .repr_model import distill_loss
from .repr_train import evaluate
from .scratch_data import key
from .scratch_plus import hashes,tensor_batch
from .util import cpu,get_json,put_json,rss_mb,seed_all

SOURCE_FREEZE='623f2fdb44ea64f189576df9e2c0308023f6cf0a8cf475299f40676dfdeb1c1a'
OLD=Path('/agent/workspace/recovery/phrase-run-v2')
ARMS=('old','broad')


def setup(a):
    cache.base_checks(a);coh=cache.read_cohorts(a)
    if sha256(OLD/'freeze.json')!=SOURCE_FREEZE or sha256(OLD/'anchor.safetensors')!=old.ANCHOR_HASH or sha256(OLD/'teacher.safetensors')!=old.TEACHER_HASH or sha256(OLD/'teacher.json')!=old.TEACHER_META:
        raise ValueError('Frozen predecessor changed')
    cfg=get_json(a.config);_,roots,internal,dev,_,_=inputs(a.data,get_json(a.prior))
    if h.row_digest(roots)!=old.ROOTS_HASH:raise ValueError('Replay root identity changed')
    tm=get_json(a.out/'teacher-broad.json');tp=a.out/'teacher-broad.safetensors'
    if sha256(tp)!=tm['sha256'] or tm['selected_sha256']!=cache.SELECT or tm['teacher_assets']!=cache.ASSETS or tm['teacher_revision']!=cache.REVISION or tm['shape']!=[1205,2] or tm['deterministic_passes']!=2:
        raise ValueError('Broad train-only teacher cache changed')
    broad=load_file(str(tp))['logits'];full=load_file(str(OLD/'teacher.safetensors'))['logits'];anchor=load_file(str(OLD/'anchor.safetensors'))['logits']
    targets={'broad':broad,'old':torch.cat((full[:137],full[138:]))}
    if anchor.shape!=(len(roots),2) or any(x.shape!=(1205,2) or not torch.isfinite(x).all() for x in targets.values()):raise ValueError('Cache values invalid')
    model,tok,_=load_bundle(a.base);del model
    seq={k:teacher_tokens(tok,v,64) for k,v in coh.items()}
    if any((x.label,len(s))!=(y.label,len(t)) for x,s,y,t in zip(coh['old'],seq['old'],coh['broad'],seq['broad'])):raise ValueError('Label/length slot mismatch')
    if digest(seq['broad'])!=tm['token_ids_sha256']:raise ValueError('Broad tokenization changed')
    data={k:list(zip(seq[k],[r.label for r in coh[k]])) for k in ARMS}
    rootdata=list(zip(teacher_tokens(tok,roots,64),[r.label for r in roots]));valid=list(zip(teacher_tokens(tok,internal,64),[r.label for r in internal]))
    return cfg,coh,roots,internal,dev,data,rootdata,valid,targets,anchor,tok


def lock(a,cfg,coh,roots,internal):
    source=old.source_hashes();root=Path(__file__).parent
    for n in ('phrase_coverage_data.py','phrase_coverage_amended.py','phrase_coverage_reduced.py','phrase_coverage_cache.py','phrase_coverage_train.py'):
        source[n]=sha256(root/n)
    plans={str(s):digest(old.plan(s,1205,len(roots),cfg)) for s in cfg['seeds']}
    ident=dict(protocol='post-feasibility matched old-vs-broader source, 1205 train phrases',source=source,runtime=h.runtime(),
       candidate=tree.BASE_HASHES,tree_sha256=list(tree.TREE_HASHES),config_sha256=old.CONFIG_HASH,prior_sha256=sha256(a.prior),
       strict_feasibility_sha256=cache.STRICT_AUDIT,amended_feasibility_sha256=cache.AMENDED_AUDIT,
       reduced_feasibility_sha256=sha256(a.out/'reduced-feasibility.json'),reduced_design_sha256=cache.DESIGN,
       cohorts_lock_sha256=sha256(a.out/'cohorts-lock.json'),cohorts_sha256=sha256(a.out/'cohorts.json'),
       old_cohort_sha256=cache.OLD,broad_cohort_sha256=cache.SELECT,old_source_freeze_sha256=SOURCE_FREEZE,
       old_teacher_sha256=old.TEACHER_HASH,anchor_sha256=old.ANCHOR_HASH,broad_teacher_sha256=sha256(a.out/'teacher-broad.safetensors'),
       broad_teacher_meta_sha256=sha256(a.out/'teacher-broad.json'),root_sha256=h.row_digest(roots),internal_sha256=h.row_digest(internal),
       batch_plan_sha256=plans,original_test_opened=False,dev_used_for_exclusion=True,post_feasibility_adjustment=True)
    p=a.out/'lock.json'
    if p.exists():
        if get_json(p)!=ident:raise ValueError('Study lock changed')
    else:put_json(p,ident)
    return ident


def fit(a):
    h.ensure_fit_allowed(a.out);cfg,coh,roots,internal,_,data,rootdata,valid,targets,anchor,_=setup(a)
    l=lock(a,cfg,coh,roots,internal);lh=sha256(a.out/'lock.json');folder=a.out/'arms';expected={f'{arm}-{s}' for s in cfg['seeds'] for arm in ARMS}
    if folder.exists() and not {p.name for p in folder.iterdir()}<=expected:raise ValueError('Unexpected arm inventory')
    for seed in cfg['seeds']:
      steps=old.plan(seed,1205,len(roots),cfg);ph=l['batch_plan_sha256'][str(seed)]
      if len(steps)!=38 or digest(steps)!=ph:raise ValueError('Batch plan mismatch')
      for arm in ARMS:
        d=folder/f'{arm}-{seed}';d.mkdir(parents=True,exist_ok=True);done=d/'done.json';cp=d/'checkpoints'
        if done.exists():h.validate_done(d,arm,seed,lh,ph,len(steps));print('skip completed',arm,seed,flush=True);continue
        seed_all(seed);model,_,meta=load_bundle(a.base);model.train();opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
        start=0;spent=0.;sums=[0.,0.,0.];trace=[];state,_=h.load_latest_checkpoint(cp,arm,seed,lh,ph,len(steps))
        if state is not None:
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.random.set_rng_state(state['rng'])
            start=state['next_batch'];spent=state['seconds'];sums=state['sums'];trace=state['rng_trace'];print('resume',arm,seed,start,flush=True)
        t0=time.monotonic()
        for j,step in enumerate(steps):
            if j<start:continue
            pi,ri=step['phrases'],step['roots'];items=[data[arm][k] for k in pi]+[rootdata[k] for k in ri];n=len(pi)
            x,mask,y=tensor_batch(items,list(range(len(items))));trace.append(hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest())
            opt.zero_grad(set_to_none=True);z=model(x,mask);pz,rz=z[:n],z[n:];py,ry=y[:n],y[n:]
            hard=F.cross_entropy(rz,ry,label_smoothing=cfg['label_smoothing']);kl=distill_loss(rz,anchor[ri],cfg)
            root=(1-cfg['anchor_weight'])*hard+cfg['anchor_weight']*kl
            gold,teacher=old.target_losses(pz,py,targets[arm][pi],cfg);target=1.0*gold+0.0*teacher
            loss=root+cfg['phrase_weight']*target
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
            opt.step()
            for k,v in enumerate((root,gold,teacher)):sums[k]+=float(v.detach())
            if (j+1)%cfg['checkpoint_every']==0 or j+1==len(steps):
                h.write_checkpoint(cp,dict(arm=arm,seed=seed,lock_sha256=lh,plan_sha256=ph,total_updates=len(steps),next_batch=j+1,
                    model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),rng_trace=trace,
                    seconds=spent+time.monotonic()-t0,sums=sums));print(arm,seed,'batch',j+1,'/',len(steps),flush=True)
        scores=evaluate(model,valid,96)
        meta=dict(meta,research=dict(stage='adaptive matched 1205 train-phrase source',arm=arm,seed=seed,
                   base_weights_sha256=tree.BASE_HASHES['model.safetensors'],lineage='random-init; inherited pretrained SST2 DistilBERT and WordPiece'))
        h.install_bundle(d,model,a.base,meta,start,len(steps));state,ch=h.load_latest_checkpoint(cp,arm,seed,lh,ph,len(steps))
        if state is None or state['next_batch']!=len(steps):raise ValueError('Missing final checkpoint')
        put_json(done,dict(arm=arm,seed=seed,lock_sha256=lh,plan_sha256=ph,updates=len(steps),internal=scores,checkpoint_sha256=ch,
                           rng_trace=trace,loss_components=[v/len(steps) for v in sums],seconds=spent+time.monotonic()-t0,
                           peak_process_rss_mib=rss_mb(),bundle_sha256=hashes(d/'bundle')))
        print('complete',arm,seed,'internal',scores['accuracy'],flush=True)


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():raise ValueError('Freeze or dev marker already exists')
    cfg,coh,roots,internal,*_=setup(a);l=lock(a,cfg,coh,roots,internal);lh=sha256(a.out/'lock.json')
    expected={f'{arm}-{s}' for s in cfg['seeds'] for arm in ARMS}
    if {p.name for p in (a.out/'arms').iterdir()}!=expected:raise ValueError('Wrong arm inventory')
    records=[]
    for seed in cfg['seeds']:
        n=len(old.plan(seed,1205,len(roots),cfg));pair=[h.validate_done(a.out/'arms'/f'{arm}-{seed}',arm,seed,lh,l['batch_plan_sha256'][str(seed)],n) for arm in ARMS]
        if pair[0]['rng_trace']!=pair[1]['rng_trace']:raise ValueError('Paired dropout RNG traces differ')
        records.extend(pair)
    pick=sorted([r for r in records if r['arm']=='broad'],key=lambda x:(-x['internal']['accuracy'],x['internal']['loss'],x['seed']))[0]
    put_json(a.out/'freeze.json',dict(lock_sha256=lh,arms=records,exploratory_nominee=dict(arm='broad',seed=pick['seed']),
       rule='reused train-internal accuracy then loss then seed',independent_evaluation_nominee='unchanged seed201',
       primary='mean broad-minus-old binary accuracy on reused dev',original_test_opened=False,post_feasibility_adjustment=True))
    print('freeze',sha256(a.out/'freeze.json'),'nominee',pick['seed'],flush=True)


def dev(a):
    if not (a.out/'freeze.json').exists():raise ValueError('Freeze required before dev scoring')
    cfg,coh,roots,internal,rows,*rest=setup(a);tok=rest[-1];l=lock(a,cfg,coh,roots,internal);f=get_json(a.out/'freeze.json');fh=sha256(a.out/'freeze.json')
    if f['lock_sha256']!=sha256(a.out/'lock.json'):raise ValueError('Freeze lock mismatch')
    expected={f'{arm}-{s}' for s in cfg['seeds'] for arm in ARMS}
    if len(f['arms'])!=len(expected) or {f"{r['arm']}-{r['seed']}" for r in f['arms']}!=expected:raise ValueError('Frozen arm inventory changed')
    for r in f['arms']:
        d=a.out/'arms'/f"{r['arm']}-{r['seed']}";n=len(old.plan(r['seed'],1205,len(roots),cfg))
        if h.validate_done(d,r['arm'],r['seed'],f['lock_sha256'],l['batch_plan_sha256'][str(r['seed'])],n)!=r:raise ValueError('Frozen record changed')
    dh=h.row_digest(rows);marker=dict(freeze_sha256=fh,dev_rows_sha256=dh,split='original repeatedly reused SST dev',original_test_opened=False)
    p=a.out/'dev-opened.json'
    if p.exists():
        if get_json(p)!=marker:raise ValueError('Dev marker mismatch')
    else:put_json(p,marker)
    samples=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows]);vals={}
    for r in f['arms']:vals[f"{r['arm']}-{r['seed']}"]=h.prediction_file(a,r,samples,dh)
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))};gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups)
    pairs=[];diffs=[]
    for seed in cfg['seeds']:
        t=np.array(vals[f'broad-{seed}']['predictions'])==gold;c=np.array(vals[f'old-{seed}']['predictions'])==gold
        d=t.astype(float)-c.astype(float);diffs.append(d);pairs.append(dict(seed=seed,broad_minus_old=float(d.mean()),corrected=int((d>0).sum()),newly_wrong=int((d<0).sum())))
    mean=np.mean(np.stack(diffs),axis=0);sums=np.bincount(gid,weights=mean,minlength=ng);counts=np.bincount(gid,minlength=ng);rng=np.random.default_rng(cfg['bootstrap_seed']);boot=[]
    for _ in range(cfg['bootstrap_replicates']):
        ix=rng.integers(0,ng,size=ng);boot.append(sums[ix].sum()/counts[ix].sum())
    report=dict(freeze_sha256=fh,split=marker['split'],primary='binary accuracy',results={k:{x:y for x,y in v.items() if x!='predictions'} for k,v in vals.items()},
       paired=pairs,primary_mean_broad_minus_old=float(mean.mean()),paired_group_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
       caveat='Post-feasibility adaptive source selection, reused dev, two seeds share one base; source sets differ in content and difficulty.',original_test_opened=False)
    p=a.out/'report.json'
    if p.exists():
        if get_json(p)!=report:raise ValueError('Report changed')
    else:put_json(p,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','freeze','dev'])
    for n in ('data','base','tree-a','tree-b','out','prior','teacher','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    with h.writer(a.out):{'fit':fit,'freeze':freeze,'dev':dev}[a.stage](a)
if __name__=='__main__':main()
