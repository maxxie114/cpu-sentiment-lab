"""Post-prior-dev symmetric matched-source continuation; no test split access.

The external selection lock uses {"sha256": <selection file hash>}.
The future precommit must contain a repository-relative ``sources`` hash map.
Neither is created here: both must exist before fitting.
"""
import argparse, hashlib, json, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
import scipy
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from . import phrase_coverage_cache as cache, phrase_target_train as old, composition_data as tree, instance_transfer as h, phrase_symmetric_data as sym
from .data import sha256
from .kd_cache import digest, teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .repr_model import distill_loss
from .repr_train import evaluate
from .scratch_data import key
from .scratch_plus import hashes, tensor_batch
from .util import cpu, get_json, put_json, rss_mb, seed_all

COVERAGE=Path('/agent/workspace/recovery/coverage-run')
OLD=Path('/agent/workspace/recovery/phrase-run-v2')
OUTPUT=Path('/agent/workspace/recovery/matched-run')
PRIOR_FREEZE='e3cc777d2e378eb8e48496011b64aaf0020bf6727581c3bddcc51428d68d513a'
PRIOR_LOCK='66573c53da4a6b2be00fcb2a9cb0db52b02bed4ff2a306f613376ded889a5ce1'
BROAD_TEACHER='8fda864f1a40231622a4fdb4d4859a9f003cfb13ee60d86f69dab9f25501b5cd'
OLD_FREEZE='623f2fdb44ea64f189576df9e2c0308023f6cf0a8cf475299f40676dfdeb1c1a'
ARMS=('old','broad')


def output_guard(a):
    if a.out.is_symlink() or a.out.resolve()!=OUTPUT:raise ValueError('Unexpected or symlinked output root')


def source_hashes():
    source=old.source_hashes();root=Path(__file__).parent
    names={'phrase_coverage_data.py','phrase_coverage_amended.py','phrase_coverage_reduced.py',
           'phrase_coverage_cache.py','phrase_coverage_train.py','phrase_symmetric_train.py'}
    names.update(p.name for p in root.glob('phrase_symmetric*.py'))
    source.update({name:sha256(root/name) for name in sorted(names)})
    return source


def verify_precommit(out):
    path=out/'precommit.json'
    if path.is_symlink() or not path.is_file():raise ValueError('Public precommit missing')
    obj=get_json(path)
    if not isinstance(obj,dict) or not isinstance(obj.get('sources'),dict):raise ValueError('Precommit sources missing')
    root=Path(__file__).parents[2].resolve();declared=obj['sources']
    expected={'src/cpu_sentiment/'+name:value for name,value in source_hashes().items()}
    if any(declared.get(name)!=value for name,value in expected.items()):raise ValueError('Precommit sources missing or changed')
    for name,value in declared.items():
        if not isinstance(name,str) or not isinstance(value,str):raise ValueError('Malformed precommit sources')
        p=root/name
        if p.is_symlink() or not p.is_file() or root not in p.resolve().parents or sha256(p)!=value:raise ValueError('Precommit source changed: '+name)
    return sha256(path)


def select_rows(out, cohorts):
    p=out/'selection.json';lp=out/'selection-lock.json'
    if p.is_symlink() or lp.is_symlink():raise ValueError('Symlinked selection')
    lock=get_json(lp)
    if not isinstance(lock,dict) or lock.get('sha256')!=sha256(p):raise ValueError('Selection lock mismatch')
    v=get_json(p)
    if not isinstance(v,dict) or not {'indices','old_selected_sha256','broad_selected_sha256','selection_salt'}<=set(v):raise ValueError('Malformed selection')
    ix=v['indices']
    if not isinstance(ix,list) or len(ix)<512 or any(type(i) is not int or not 0<=i<1205 for i in ix) or len(set(ix))!=len(ix):raise ValueError('Invalid selection indices')
    if v['selection_salt']!=sym.SALT:raise ValueError('Invalid selection salt')
    if lock.get('selection_salt')!=sym.SALT or lock.get('precommit_sha256')!=sha256(out/'precommit.json') or lock.get('selected_indices_sha256')!=digest(ix):raise ValueError('Selection provenance mismatch')
    if set(cohorts)!=set(ARMS) or any(len(cohorts[k])!=1205 for k in ARMS):raise ValueError('Invalid source cohort size')
    selected={k:[cohorts[k][i] for i in ix] for k in ARMS}
    for k in ARMS:
        if cache.rowdigest(selected[k])!=v[k+'_selected_sha256']:raise ValueError('Selected row hash mismatch')
        labels=Counter(r.label for r in selected[k])
        if set(labels)!={0,1} or labels[0]!=labels[1]:raise ValueError('Selected labels must be balanced binary')
    return ix,selected


def validate_slots(coh,seq):
    if set(coh)!=set(ARMS) or set(seq)!=set(ARMS):raise ValueError('Wrong arms')
    n=len(coh['old'])
    if any(len(coh[k])!=n or len(seq[k])!=n for k in ARMS):raise ValueError('Slot count mismatch')
    if any((a.label,len(x))!=(b.label,len(y)) for a,x,b,y in zip(coh['old'],seq['old'],coh['broad'],seq['broad'])):raise ValueError('Label/length slot mismatch')


def rng_hash(state):
    return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()


def validate_done(d,arm,seed,lh,ph,n):
    r=h.validate_done(d,arm,seed,lh,ph,n)
    state,ch=h.load_latest_checkpoint(d/'checkpoints',arm,seed,lh,ph,n)
    if state is None or r.get('post_update_rng_sha256')!=rng_hash(state['rng']):raise ValueError('Final post-update RNG mismatch')
    return r


def validate_pair(pair):
    if len(pair)!=2 or pair[0]['rng_trace']!=pair[1]['rng_trace']:raise ValueError('Paired dropout RNG traces differ')
    if not pair[0].get('post_update_rng_sha256') or pair[0]['post_update_rng_sha256']!=pair[1].get('post_update_rng_sha256'):
        raise ValueError('Paired post-update RNG states differ')


def validate_selection_proof(out):
    proof=get_json(out/'selection-proof.json')
    if (not proof.get('public_download_verified') or not sym.valid_public_url(proof.get('share_url',''))
        or proof.get('archive_sha256')!=sha256(out/'selection.zip') or proof.get('archive_sha256')!=sha256(out/'selection-public.zip')
        or proof.get('selection_sha256')!=sha256(out/'selection.json')
        or proof.get('selection_lock_sha256')!=sha256(out/'selection-lock.json')
        or proof.get('precommit_sha256')!=sha256(out/'precommit.json')):
        raise ValueError('Selection publication proof mismatch')
    with ZipFile(out/'selection.zip') as z:
        for n in ('selection.json','selection-lock.json'):
            if z.read(n)!=(out/n).read_bytes():raise ValueError('Published selection archive differs: '+n)
    return sha256(out/'selection-proof.json')


def setup(a):
    output_guard(a);sym.validate_precommit(a);validate_selection_proof(a.out)
    # base_checks must see the original study output, not the new output.
    prior_args=SimpleNamespace(**{**vars(a),'out':COVERAGE})
    cache.base_checks(prior_args)
    for path,expected in ((COVERAGE/'freeze.json',PRIOR_FREEZE),(COVERAGE/'lock.json',PRIOR_LOCK),
                          (COVERAGE/'teacher-broad.safetensors',BROAD_TEACHER),
                          (COVERAGE/'postfit-root-overlap-audit.json','5a48b48d375c9a4c24ec4a8aacd1a3e43b002338b3cfd6f92ca121f07fd9dbf4'),
                          (COVERAGE/'postfit-label-conflict-audit.json','69f8d1222c4ae4ad405523d92dab96641ecdaaaa3717e7ffe83f6c1b90bbb1a4'),
                          (OLD/'freeze.json',OLD_FREEZE),(OLD/'teacher.safetensors',old.TEACHER_HASH),
                          (OLD/'teacher.json',old.TEACHER_META),(OLD/'anchor.safetensors',old.ANCHOR_HASH)):
        if path.is_symlink() or sha256(path)!=expected:raise ValueError('Frozen predecessor changed: '+path.name)
    pre_hash=verify_precommit(a.out);pre=get_json(a.out/'precommit.json')
    selection=get_json(a.out/'selection.json');selection_lock=get_json(a.out/'selection-lock.json')
    if not isinstance(pre.get('selection_salt'),str) or not pre['selection_salt'] or selection.get('selection_salt')!=pre['selection_salt'] or selection_lock.get('precommit_sha256')!=pre_hash:
        raise ValueError('Selection is not bound to the precommit and its salt')
    all_coh=cache.read_cohorts(SimpleNamespace(out=COVERAGE));ix,coh=select_rows(a.out,all_coh)
    cfg=get_json(a.config)
    if cfg.get('seeds')!=[461,467] or cfg.get('epochs')!=1:raise ValueError('Unexpected seed or epoch configuration')
    _,roots,internal,dev,_,_=inputs(a.data,get_json(a.prior))
    if h.row_digest(roots)!=old.ROOTS_HASH:raise ValueError('Replay root identity changed')
    tm=get_json(COVERAGE/'teacher-broad.json');tp=COVERAGE/'teacher-broad.safetensors'
    if sha256(tp)!=tm['sha256'] or tm['selected_sha256']!=cache.SELECT or tm['teacher_assets']!=cache.ASSETS or tm['teacher_revision']!=cache.REVISION or tm['shape']!=[1205,2] or tm['deterministic_passes']!=2:
        raise ValueError('Broad train-only teacher cache changed')
    broad=load_file(str(tp))['logits'];full=load_file(str(OLD/'teacher.safetensors'))['logits'];anchor=load_file(str(OLD/'anchor.safetensors'))['logits']
    if broad.shape!=(1205,2) or full.shape!=(1206,2) or anchor.shape!=(len(roots),2) or not all(torch.isfinite(x).all() for x in (broad,full,anchor)):raise ValueError('Cache values invalid')
    reduced=torch.cat((full[:137],full[138:]))
    targets={'broad':broad[ix], 'old':reduced[ix]}
    model,tok,_=load_bundle(a.base);del model
    all_seq={k:teacher_tokens(tok,v,64) for k,v in all_coh.items()}
    if digest(all_seq['broad'])!=tm['token_ids_sha256']:raise ValueError('Broad tokenization changed')
    seq={k:[all_seq[k][i] for i in ix] for k in ARMS}
    exact={k:tok([r.text for r in coh[k]],truncation=False,padding=False,return_attention_mask=False)['input_ids'] for k in ARMS}
    if any(any(len(x)>64 for x in exact[k]) or exact[k]!=seq[k] for k in ARMS):raise ValueError('Untruncated WordPiece tokens differ from model inputs')
    validate_slots(coh,exact)
    data={k:list(zip(seq[k],[r.label for r in coh[k]])) for k in ARMS}
    rootdata=list(zip(teacher_tokens(tok,roots,64),[r.label for r in roots]));valid=list(zip(teacher_tokens(tok,internal,64),[r.label for r in internal]))
    return cfg,coh,roots,internal,dev,data,rootdata,valid,targets,anchor,tok


def lock(a,cfg,coh,roots,internal):
    precommit_hash=verify_precommit(a.out);source=source_hashes()
    plans={str(s):digest(old.plan(s,len(coh['old']),len(roots),cfg)) for s in cfg['seeds']}
    runtime=dict(h.runtime(),scipy=scipy.__version__)
    data_files=('sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev',h.SHARD)
    ident=dict(protocol='post-prior-dev symmetric matched source',source=source,runtime=runtime,
       precommit_sha256=precommit_hash,selection_sha256=sha256(a.out/'selection.json'),selection_lock_sha256=sha256(a.out/'selection-lock.json'),
       selection_proof_sha256=validate_selection_proof(a.out),
       selected_rows={k:cache.rowdigest(coh[k]) for k in ARMS},selection_count=len(coh['old']),
       candidate=tree.BASE_HASHES,tree_sha256=list(tree.TREE_HASHES),config=cfg,config_sha256=old.CONFIG_HASH,prior_sha256=sha256(a.prior),
       data_sha256={name:sha256(a.data/name) for name in data_files},
       prior_freeze_sha256=PRIOR_FREEZE,prior_lock_sha256=PRIOR_LOCK,
       prior_root_overlap_audit_sha256=sha256(COVERAGE/'postfit-root-overlap-audit.json'),
       prior_label_conflict_audit_sha256=sha256(COVERAGE/'postfit-label-conflict-audit.json'),
       strict_feasibility_sha256=cache.STRICT_AUDIT,amended_feasibility_sha256=cache.AMENDED_AUDIT,
       reduced_feasibility_sha256=sha256(COVERAGE/'reduced-feasibility.json'),reduced_design_sha256=cache.DESIGN,
       cohorts_lock_sha256=sha256(COVERAGE/'cohorts-lock.json'),cohorts_sha256=sha256(COVERAGE/'cohorts.json'),
       old_cohort_sha256=cache.OLD,broad_cohort_sha256=cache.SELECT,old_source_freeze_sha256=OLD_FREEZE,
       old_teacher_sha256=old.TEACHER_HASH,old_teacher_meta_sha256=old.TEACHER_META,anchor_sha256=old.ANCHOR_HASH,
       broad_teacher_sha256=BROAD_TEACHER,broad_teacher_meta_sha256=sha256(COVERAGE/'teacher-broad.json'),
       root_sha256=h.row_digest(roots),internal_sha256=h.row_digest(internal),
       batch_plan_sha256=plans,post_prior_dev=True,original_test_opened=False)
    p=a.out/'lock.json'
    if p.exists():
        if get_json(p)!=ident:raise ValueError('Study lock changed')
    else:put_json(p,ident)
    return ident


def fit(a):
    h.ensure_fit_allowed(a.out);output_guard(a);verify_precommit(a.out)
    cfg,coh,roots,internal,_,data,rootdata,valid,targets,anchor,_=setup(a)
    l=lock(a,cfg,coh,roots,internal);lh=sha256(a.out/'lock.json');folder=a.out/'arms';expected={f'{arm}-{s}' for s in cfg['seeds'] for arm in ARMS}
    if folder.exists() and not {p.name for p in folder.iterdir()}<=expected:raise ValueError('Unexpected arm inventory')
    for seed in cfg['seeds']:
      steps=old.plan(seed,len(coh['old']),len(roots),cfg);ph=l['batch_plan_sha256'][str(seed)]
      if len(steps)!=(len(coh['old'])+cfg['phrases_per_batch']-1)//cfg['phrases_per_batch'] or digest(steps)!=ph:raise ValueError('Batch plan mismatch')
      for arm in ARMS:
        d=folder/f'{arm}-{seed}';d.mkdir(parents=True,exist_ok=True);done=d/'done.json';cp=d/'checkpoints'
        if done.exists():validate_done(d,arm,seed,lh,ph,len(steps));print('skip completed',arm,seed,flush=True);continue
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
        meta=dict(meta,research=dict(stage='post-prior-dev symmetric matched train-phrase source',arm=arm,seed=seed,
                   base_weights_sha256=tree.BASE_HASHES['model.safetensors'],lineage='random-initialized student lineage; inherited pretrained SST2 DistilBERT teacher supervision and WordPiece'))
        h.install_bundle(d,model,a.base,meta,start,len(steps));state,ch=h.load_latest_checkpoint(cp,arm,seed,lh,ph,len(steps))
        if state is None or state['next_batch']!=len(steps):raise ValueError('Missing final checkpoint')
        put_json(done,dict(arm=arm,seed=seed,lock_sha256=lh,plan_sha256=ph,updates=len(steps),checkpoint_sha256=ch,
                           rng_trace=trace,post_update_rng_sha256=rng_hash(state['rng']),loss_components=[v/len(steps) for v in sums],seconds=spent+time.monotonic()-t0,
                           peak_process_rss_mib=rss_mb(),bundle_sha256=hashes(d/'bundle')))
        print('complete',arm,seed,flush=True)


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():raise ValueError('Freeze or dev marker already exists')
    cfg,coh,roots,internal,*_=setup(a);l=lock(a,cfg,coh,roots,internal);lh=sha256(a.out/'lock.json')
    expected={f'{arm}-{s}' for s in cfg['seeds'] for arm in ARMS}
    if {p.name for p in (a.out/'arms').iterdir()}!=expected:raise ValueError('Wrong arm inventory')
    records=[]
    for seed in cfg['seeds']:
        n=len(old.plan(seed,len(coh['old']),len(roots),cfg));pair=[validate_done(a.out/'arms'/f'{arm}-{seed}',arm,seed,lh,l['batch_plan_sha256'][str(seed)],n) for arm in ARMS]
        validate_pair(pair)
        records.extend(pair)
    put_json(a.out/'freeze.json',dict(lock_sha256=lh,arms=records,
       independent_evaluation_nominee='unchanged seed201',
       primary='mean broad-minus-old binary accuracy on reused dev',original_test_opened=False,post_prior_dev=True))
    print('freeze',sha256(a.out/'freeze.json'),flush=True)


def dev(a):
    if not (a.out/'freeze.json').exists():raise ValueError('Freeze required before dev scoring')
    cfg,coh,roots,internal,rows,*rest=setup(a);tok=rest[-1];l=lock(a,cfg,coh,roots,internal);f=get_json(a.out/'freeze.json');fh=sha256(a.out/'freeze.json')
    if f['lock_sha256']!=sha256(a.out/'lock.json'):raise ValueError('Freeze lock mismatch')
    expected={f'{arm}-{s}' for s in cfg['seeds'] for arm in ARMS}
    if len(f['arms'])!=len(expected) or {f"{r['arm']}-{r['seed']}" for r in f['arms']}!=expected:raise ValueError('Frozen arm inventory changed')
    for r in f['arms']:
        d=a.out/'arms'/f"{r['arm']}-{r['seed']}";n=len(old.plan(r['seed'],len(coh['old']),len(roots),cfg))
        if validate_done(d,r['arm'],r['seed'],f['lock_sha256'],l['batch_plan_sha256'][str(r['seed'])],n)!=r:raise ValueError('Frozen record changed')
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
       caveat='Post-prior-dev adaptive symmetric source selection, reused dev, two seeds share one base; source sets differ in content and difficulty.',original_test_opened=False)
    p=a.out/'report.json'
    if p.exists():
        if get_json(p)!=report:raise ValueError('Report changed')
    else:put_json(p,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','freeze','dev'])
    for n in ('data','base','tree-a','tree-b','out','prior','teacher','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1);output_guard(a)
    with h.writer(a.out):{'fit':fit,'freeze':freeze,'dev':dev}[a.stage](a)
if __name__=='__main__':main()
