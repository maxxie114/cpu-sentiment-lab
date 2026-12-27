"""Matched true versus swapped SST train-tree composition for binary student."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from . import composition_data as data_module
from . import instance_transfer as hardened
from .data import Row,sha256
from .kd_cache import digest,teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .repr_model import distill_loss
from .repr_train import evaluate
from .scratch_data import key
from .scratch_plus import batches,hashes,tensor_batch
from .util import cpu,get_json,put_json,rss_mb,seed_all

CONFIG_HASH='2e3f6868ce2a25e846a9d5db8a69c8faf4abd8d559ec95a6736055ed92916306'
DATA_SOURCE_HASH='a5a03b87b50b97d28d03dc2406b88c703cecda3618cdecd982c7bc2b8597170f'
AUDIT_HASH='af8cbafff1affe50aa2e83049f2093c2ae1ad7ee01a5a087384e2ea5d0489727'
BLOCKS_HASH='be0641b162b7380ab863f6582fa31c692ec1ca37e159d2198abf82165d0b914a'
ANCHOR_HASH='9996906496b6cb7c9b488b659f6dd3f5cdb16242f9a1b7d7ebe0bb5c55466b98'
ROOTS_HASH='08d2ad34e3724079286765e281afd57247342751002cb8cb7a882126a68b43e4'
PRIOR_FREEZE='703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f'


def relation_loss(logits,grades,swapped,margin):
    if grades.ndim!=2 or grades.shape[1]!=3 or len(grades)==0 or len(grades)%2 or logits.shape!=(len(grades)*3,2):
        raise ValueError('Expected an even number of grade-matched triples')
    n=len(grades)
    if bool(((grades<0)|(grades>4)).any()) or not torch.equal(grades[0::2],grades[1::2]):
        raise ValueError('Block grades differ or are invalid')
    sign=(2*grades[:,0]-grades[:,1]-grades[:,2]).sign()
    if bool((sign==0).any()):raise ValueError('Zero ordinal relation not permitted')
    score=logits[:,1]-logits[:,0];other=torch.arange(n,device=grades.device)
    if swapped:other=other^1
    relative=score[:n]-.5*(score[n:2*n][other]+score[2*n:3*n][other])
    return F.softplus(margin-sign*relative).mean()


def triple_node_ce(logits,grades,smoothing):
    n=len(grades)
    if logits.shape!=(3*n,2):raise ValueError('Wrong node-logit layout')
    ordered=torch.cat((grades[:,0],grades[:,1],grades[:,2]))
    use=ordered.ne(2)
    if not bool(use.any()):raise ValueError('No polar node labels')
    return F.cross_entropy(logits[use],(ordered[use]>2).long(),label_smoothing=smoothing)


def plan(seed,nblocks,nroots,cfg):
    rng=np.random.default_rng(seed);order=rng.permutation(nblocks).tolist();batch=cfg['blocks_per_batch']
    nsteps=(nblocks+batch-1)//batch;needed=nsteps*cfg['roots_per_batch']
    if needed>nroots:raise ValueError('Insufficient distinct root replay rows')
    roots=rng.permutation(nroots)[:needed].tolist()
    return [dict(blocks=order[i*batch:(i+1)*batch],roots=roots[i*cfg['roots_per_batch']:(i+1)*cfg['roots_per_batch']]) for i in range(nsteps)]


def check_output(a):
    out=a.out.resolve()
    for p in [a.data,a.base,a.tree_a.parent,a.control,Path('/agent/workspace/recovery/replicate-run'),
              Path('/agent/workspace/recovery/transfer-run'),Path('/agent/workspace/recovery/composition-run')]:
        p=p.resolve()
        if out==p or out in p.parents or p in out.parents:raise ValueError('Output overlaps data or prior study')


def setup(a):
    check_output(a)
    if a.config.is_symlink() or sha256(a.config)!=CONFIG_HASH:raise ValueError('Composition config mismatch')
    if sha256(Path(__file__).with_name('composition_data.py'))!=DATA_SOURCE_HASH:raise ValueError('Composition selection source changed')
    if sha256(a.out/'data-audit.json')!=AUDIT_HASH:raise ValueError('Post-amendment data audit changed')
    if sha256(a.control/'freeze.json')!=PRIOR_FREEZE:raise ValueError('Prior control freeze changed')
    blocks,audit=data_module.prepare(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    if not audit['feasible'] or audit['blocks_sha256']!=BLOCKS_HASH or get_json(a.out/'data-audit.json')!=audit:
        raise ValueError('Feasibility/selection audit changed')
    cfg=get_json(a.config);prior=get_json(a.prior);_,roots,internal,dev,_,_=inputs(a.data,prior)
    if hardened.row_digest(roots)!=ROOTS_HASH:raise ValueError('Historical root identity changed')
    model,tok,_=load_bundle(a.base);del model
    flat=[x for pair in blocks for x in pair]
    def encode(field,index):
        rows=[Row(x['root'],x[field],x['grades'][index]) for x in flat]
        return list(zip(teacher_tokens(tok,rows,64),[x['grades'][index] for x in flat]))
    parents,left,right=encode('parent',0),encode('left',1),encode('right',2)
    rootdata=list(zip(teacher_tokens(tok,roots,64),[r.label for r in roots]))
    valid=list(zip(teacher_tokens(tok,internal,64),[r.label for r in internal]))
    info=get_json(a.out/'anchor.json')
    if sha256(a.out/'anchor.safetensors')!=ANCHOR_HASH or info.get('sha256')!=ANCHOR_HASH or info.get('rows_sha256')!=ROOTS_HASH or info.get('source')!=data_module.BASE_HASHES['model.safetensors']:
        raise ValueError('Historical seed201 anchor mismatch')
    return cfg,blocks,roots,internal,dev,parents,left,right,rootdata,valid


def source_hashes():
    root=Path(__file__).parent
    names=('composition_triples.py','composition_data.py','instance_transfer.py','data.py','kd_cache.py','model.py',
           'repr_data.py','repr_model.py','repr_train.py','scratch_data.py','scratch_plus.py','util.py',
           'kd.py','research_ordinal.py','research_tree_audit.py')
    return {n:sha256(root/n) for n in names}


def lock(a,cfg,blocks,roots,internal):
    plans={str(s):digest(plan(s,len(blocks),len(roots),cfg)) for s in cfg['seeds']}
    ident=dict(config_sha256=CONFIG_HASH,prior_sha256=sha256(a.prior),code=source_hashes(),runtime=hardened.runtime(),
               candidate=data_module.BASE_HASHES,tree_sha256=list(data_module.TREE_HASHES),audit_sha256=AUDIT_HASH,
               blocks_sha256=BLOCKS_HASH,root_sha256=hardened.row_digest(roots),internal_sha256=hardened.row_digest(internal),
               train_data={str(p.relative_to(a.data)):sha256(p) for p in sorted(a.data.rglob('*')) if p.is_file()},
               prior_control_freeze=PRIOR_FREEZE,anchor_sha256=ANCHOR_HASH,batch_plan_sha256=plans,
               binary_primary=True,auxiliary_five_grade_train_only=True,original_test_opened=False,
               dev_scope='dev texts and labels read for overlap exclusion; dev not scored before freeze')
    p=a.out/'lock.json'
    if p.exists():
        if get_json(p)!=ident:raise ValueError('Composition source/data/runtime lock changed')
    else:put_json(p,ident)
    return ident


def fit(a):
    hardened.ensure_fit_allowed(a.out)
    cfg,blocks,roots,internal,_,parents,left,right,rootdata,valid=setup(a);l=lock(a,cfg,blocks,roots,internal)
    allowed={f'{arm}-{seed}' for seed in cfg['seeds'] for arm in cfg['arms']};folder=a.out/'arms'
    if folder.exists() and not {p.name for p in folder.iterdir()}<=allowed:raise ValueError('Unexpected arm entry')
    anchor=load_file(str(a.out/'anchor.safetensors'))['logits']
    if tuple(anchor.shape)!=(len(roots),2) or not torch.isfinite(anchor).all():raise ValueError('Anchor values invalid')
    lhash=sha256(a.out/'lock.json')
    for seed in cfg['seeds']:
      steps=plan(seed,len(blocks),len(roots),cfg);phash=l['batch_plan_sha256'][str(seed)]
      if digest(steps)!=phash:raise ValueError('Batch plan changed')
      for arm in cfg['arms']:
        d=folder/f'{arm}-{seed}';d.mkdir(parents=True,exist_ok=True);done=d/'done.json';cp=d/'checkpoints'
        if done.exists():
            hardened.validate_done(d,arm,seed,lhash,phash,len(steps));print('skip complete',arm,seed,flush=True);continue
        seed_all(seed);model,_,meta=load_bundle(a.base);model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
        start=0;spent=0.;sums=[0.,0.,0.];trace=[]
        state,_=hardened.load_latest_checkpoint(cp,arm,seed,lhash,phash,len(steps))
        if state is not None:
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.random.set_rng_state(state['rng'])
            start=state['next_batch'];spent=state['seconds'];sums=state['sums'];trace=state['rng_trace'];print('resume',arm,seed,start,flush=True)
        t0=time.monotonic()
        for j,step in enumerate(steps):
            if j<start:continue
            ix=[z for b in step['blocks'] for z in (2*b,2*b+1)];ri=step['roots'];n=len(ix)
            items=[parents[k] for k in ix]+[left[k] for k in ix]+[right[k] for k in ix]+[rootdata[k] for k in ri]
            x,mask,y=tensor_batch(items,list(range(len(items))));grades=torch.stack((y[:n],y[n:2*n],y[2*n:3*n]),dim=1)
            trace.append(hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest())
            opt.zero_grad(set_to_none=True);z=model(x,mask);node=z[:3*n];root=z[3*n:];targets=y[3*n:]
            hard=F.cross_entropy(root,targets,label_smoothing=cfg['label_smoothing'])
            kl=distill_loss(root,anchor[ri],cfg);root_loss=(1-cfg['anchor_weight'])*hard+cfg['anchor_weight']*kl
            node_loss=triple_node_ce(node,grades,cfg['label_smoothing']);rel=relation_loss(node,grades,arm=='swapped',cfg['relation_margin'])
            loss=root_loss+cfg['node_ce_weight']*node_loss+cfg['relation_weight']*rel
            if not torch.isfinite(loss):raise ValueError('Non-finite composition loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            if not torch.isfinite(norm):raise ValueError('Non-finite composition gradient')
            opt.step()
            for k,v in enumerate((root_loss,node_loss,rel)):sums[k]+=float(v.detach())
            if (j+1)%cfg['checkpoint_every']==0 or j+1==len(steps):
                hardened.write_checkpoint(cp,dict(arm=arm,seed=seed,lock_sha256=lhash,plan_sha256=phash,total_updates=len(steps),
                  next_batch=j+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),rng_trace=trace,
                  seconds=spent+time.monotonic()-t0,sums=sums))
                print(arm,seed,'batch',j+1,'/',len(steps),flush=True)
        scores=evaluate(model,valid,96)
        meta=dict(meta,research=dict(stage='adaptive binary composition triple continuation',arm=arm,seed=seed,
             base_weights_sha256=data_module.BASE_HASHES['model.safetensors'],lineage='random-init; inherited pretrained SST2 DistilBERT and WordPiece'))
        hardened.install_bundle(d,model,a.base,meta,start,len(steps))
        state,ch=hardened.load_latest_checkpoint(cp,arm,seed,lhash,phash,len(steps))
        if state is None or state['next_batch']!=len(steps):raise ValueError('Missing final checkpoint')
        result=dict(arm=arm,seed=seed,lock_sha256=lhash,plan_sha256=phash,updates=len(steps),internal=scores,
                    checkpoint_sha256=ch,rng_trace=trace,loss_components=[v/len(steps) for v in sums],
                    seconds=spent+time.monotonic()-t0,peak_process_rss_mib=rss_mb(),bundle_sha256=hashes(d/'bundle'))
        put_json(done,result);print('complete',arm,seed,'internal',scores['accuracy'],flush=True)


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():raise ValueError('Already frozen or dev opened')
    cfg,blocks,roots,internal,*_=setup(a);l=lock(a,cfg,blocks,roots,internal);lh=sha256(a.out/'lock.json')
    expected={f'{arm}-{seed}' for seed in cfg['seeds'] for arm in cfg['arms']}
    if {p.name for p in (a.out/'arms').iterdir()}!=expected:raise ValueError('Wrong arm inventory')
    records=[]
    for seed in cfg['seeds']:
        steps=plan(seed,len(blocks),len(roots),cfg);pair=[]
        for arm in cfg['arms']:
            pair.append(hardened.validate_done(a.out/'arms'/f'{arm}-{seed}',arm,seed,lh,l['batch_plan_sha256'][str(seed)],len(steps)))
        if pair[0]['rng_trace']!=pair[1]['rng_trace']:raise ValueError('Paired dropout RNG traces differ')
        records.extend(pair)
    candidates=[r for r in records if r['arm']=='true'];pick=sorted(candidates,key=lambda x:(-x['internal']['accuracy'],x['internal']['loss'],x['seed']))[0]
    put_json(a.out/'freeze.json',dict(lock_sha256=lh,arms=records,exploratory_nominee=dict(arm='true',seed=pick['seed']),
       rule='reused train-internal accuracy then loss then seed',independent_evaluation_nominee='unchanged seed201',
       primary='binary reused-dev true-minus-swapped mean',original_test_opened=False,adaptive_after_prior_dev=True))
    print('freeze',sha256(a.out/'freeze.json'),'nominee',pick['seed'],flush=True)


def dev(a):
    if not (a.out/'freeze.json').exists():raise ValueError('Freeze required before development scoring')
    cfg,blocks,roots,internal,rows,*_=setup(a);l=lock(a,cfg,blocks,roots,internal);f=get_json(a.out/'freeze.json');fh=sha256(a.out/'freeze.json')
    if f['lock_sha256']!=sha256(a.out/'lock.json'):raise ValueError('Freeze/lock mismatch')
    expected={f'{arm}-{seed}' for seed in cfg['seeds'] for arm in cfg['arms']}
    if len(f['arms'])!=len(expected) or {f"{r['arm']}-{r['seed']}" for r in f['arms']}!=expected:raise ValueError('Frozen identities changed')
    for r in f['arms']:
        d=a.out/'arms'/f"{r['arm']}-{r['seed']}";n=len(plan(r['seed'],len(blocks),len(roots),cfg))
        current=hardened.validate_done(d,r['arm'],r['seed'],f['lock_sha256'],l['batch_plan_sha256'][str(r['seed'])],n)
        if current!=r or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Current arm differs from freeze')
    dh=hardened.row_digest(rows);marker=dict(freeze_sha256=fh,dev_rows_sha256=dh,split='original repeatedly reused SST development',original_test_opened=False)
    m=a.out/'dev-opened.json'
    if m.exists():
        if get_json(m)!=marker:raise ValueError('Dev marker mismatch')
    else:put_json(m,marker)
    _,tok,_=load_bundle(a.base);samples=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows])
    vals={r['arm']+'-'+str(r['seed']):hardened.prediction_file(a,r,samples,dh) for r in f['arms']}
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))};gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups)
    pairs=[];differences=[]
    for seed in cfg['seeds']:
        t=np.array(vals[f'true-{seed}']['predictions'])==gold;c=np.array(vals[f'swapped-{seed}']['predictions'])==gold
        d=t.astype(float)-c.astype(float);differences.append(d)
        pairs.append(dict(seed=seed,true_minus_swapped=float(d.mean()),corrected=int((d>0).sum()),newly_wrong=int((d<0).sum())))
    mean=np.mean(np.stack(differences),axis=0);sums=np.bincount(gid,weights=mean,minlength=ng);counts=np.bincount(gid,minlength=ng)
    rng=np.random.default_rng(cfg['bootstrap_seed']);boot=[]
    for _ in range(cfg['bootstrap_replicates']):
        ix=rng.integers(0,ng,size=ng);boot.append(sums[ix].sum()/counts[ix].sum())
    report=dict(freeze_sha256=fh,adaptive_after_prior_dev=True,split=marker['split'],primary='binary accuracy',
      results={k:{x:y for x,y in v.items() if x!='predictions'} for k,v in vals.items()},paired=pairs,
      primary_mean_true_minus_swapped=float(mean.mean()),paired_group_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
      caveat='Two fixed continuation seeds, one shared trained starting checkpoint, repeatedly reused dev; interval is descriptive only.',original_test_opened=False)
    p=a.out/'report.json'
    if p.exists():
        if get_json(p)!=report:raise ValueError('Existing report differs')
    else:put_json(p,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','freeze','dev'])
    for n in ('data','base','tree-a','tree-b','out','prior','control','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1);check_output(a)
    with hardened.writer(a.out):{'fit':fit,'freeze':freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
