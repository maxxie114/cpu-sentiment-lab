"""Adaptive instance-contrastive transfer on separately initialized pretext student."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow
import safetensors
from safetensors.torch import load_file
import tokenizers
import torch
from torch.nn import functional as F
import transformers

from .data import HASHES, load_split, sha256
from .kd_cache import digest, teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .repr_model import distill_loss
from .repr_train import evaluate, save
from .scratch_data import SHARD, SHARD_SHA, key
from .scratch_plus import batches, hashes, tensor_batch
from .util import cpu, get_json, put_json, rss_mb, seed_all

CONFIG=dict(seeds=[431,433],arms=['sham','instance'],batch=96,lr=0.000065,weight_decay=0.02,
            smoothing=0.025,self_weight=0.30,temperature=2.5,teacher_margin_cap=5.0,
            instance_temp=0.3,instance_weight=0.1,checkpoint_every=16,epochs=1,bootstrap_seed=20270101,
            bootstrap_replicates=10000)
BASE={'model.safetensors':'b26f37200bac8b58eaec1896ccd4b3dd2552255832cd4ab55590d746d5530dd3',
      'vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
      'model.json':'e36601f6d09f793d0cea1d861ffa4f4c87d112e3d2c95e3199f66316a9d25a73'}
ROOTS_HASH='08d2ad34e3724079286765e281afd57247342751002cb8cb7a882126a68b43e4'
ANCHOR_HASH='b8a5f4b4ca9ce8e65e3f5b2c65a4a5d7c09aeb1a748ebd788396aab45552b002'
ANCHOR_TENSOR_HASH='c5dacc954fc09ce260f830ad46d07f91cdad3c8c2c117de8c84ac3aae796c3dd'
BASE_ARCHIVE_HASH='b48cc71f4e67286e7aebf7a3f9252f7428686b5e2ca41918848cc7ce68f8517c'
PRIOR_FREEZE='703becb90359681894dc88b8a5727c3e2e9e2eb165a3eb94a55b7ab0cd87ab4f'
INDEPENDENT_BASE={'model.json':'dd091810de52da328706db3d1c2b101b9cbb7df338e30c644f75831da0118f3a',
                  'model.safetensors':'48098cd2ef048d74265b76009ab8112f480c9df9bf6ba7f56dfd57ebd048207a',
                  'vocab.txt':'07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
                  'freeze.json':'45a12bda1b9cf3ec94c02edb074a6cc9cdec8c19950f05f56ea7fa3fbfc135bd'}
EXPECTED_ARMS={f'{arm}-{seed}' for seed in CONFIG['seeds'] for arm in CONFIG['arms']}


def row_digest(rows):
    return hashlib.sha256(json.dumps([[r.id,key(r.text),r.label] for r in rows],separators=(',',':')).encode()).hexdigest()


def instance_loss(a,b,temperature=0.3):
    if a.ndim!=2 or a.shape!=b.shape or len(a)==0 or temperature<=0:raise ValueError('Invalid instance contrastive inputs')
    n=len(a);z=F.normalize(torch.cat((a,b),0),p=2,dim=-1)
    logits=(z@z.T/temperature).masked_fill(torch.eye(2*n,dtype=torch.bool,device=z.device),-torch.inf)
    targets=(torch.arange(2*n,device=z.device)+n)%(2*n)
    return F.cross_entropy(logits,targets)


def objective(a,b,labels,anchor,view_a,view_b,multiplier):
    if multiplier not in (0.,CONFIG['instance_weight']):raise ValueError('Unregistered instance weight')
    def base(x):
        ce=F.cross_entropy(x,labels,label_smoothing=CONFIG['smoothing'])
        kd=distill_loss(x,anchor,CONFIG)
        return (1-CONFIG['self_weight'])*ce+CONFIG['self_weight']*kd
    contrast=instance_loss(view_a,view_b,CONFIG['instance_temp'])
    loss=0.5*(base(a)+base(b))+multiplier*contrast
    if not torch.isfinite(loss) or not torch.isfinite(contrast):raise ValueError('Non-finite objective')
    return loss,contrast


def output_guard(a):
    out=a.out.resolve()
    for p in [a.base,a.data,a.control,Path('/agent/workspace/recovery/supcon-run'),Path('/agent/workspace/recovery/instance-run-v2'),Path('/agent/workspace/recovery/replicate-run'),Path('/agent/workspace/recovery/candidate')]:
        p=p.resolve()
        if out==p or out in p.parents or p in out.parents:raise ValueError('Output overlaps prior artifacts or data')


@contextmanager
def writer(path):
    path.mkdir(parents=True,exist_ok=True)
    with (path/'.writer.lock').open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another worker holds the replication lock')
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


def ensure_fit_allowed(path):
    if (path/'freeze.json').exists() or (path/'dev-opened.json').exists():
        raise ValueError('Study frozen or development opened; cannot fit')


def source_hashes():
    root=Path(__file__).parent
    names=('instance_transfer.py','data.py','kd_cache.py','model.py','repr_data.py','repr_model.py',
           'repr_train.py','scratch_data.py','scratch_plus.py','util.py','kd.py')
    return {n:sha256(root/n) for n in names}


def runtime():
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                transformers=transformers.__version__,tokenizers=tokenizers.__version__,
                safetensors=safetensors.__version__,pyarrow=pyarrow.__version__,threads=1,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),device='cpu')


def verify_independent_base(folder):
    if folder.is_symlink():raise ValueError('Independent-evaluation bundle is symlinked')
    for n,h in INDEPENDENT_BASE.items():
        p=folder/n
        if p.is_symlink() or sha256(p)!=h:raise ValueError('Fixed independent-evaluation bundle changed: '+n)


def prevalidate_inputs(a):
    data_root=Path('/agent/workspace/recovery/data')
    if a.data.resolve()!=data_root.resolve() or a.data.is_symlink() or data_root.is_symlink():raise ValueError('Unexpected or symlinked data root')
    allowed={'sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev',SHARD}
    paths=list(a.data.rglob('*'))
    if any(p.is_symlink() for p in paths):raise ValueError('Symlinks forbidden in data directory')
    if {str(p.relative_to(a.data)) for p in paths if p.is_file()}!=allowed:raise ValueError('Data directory contains unexpected files')
    for name in allowed:
        p=a.data/name;expected=SHARD_SHA if name==SHARD else HASHES[p.name]
        if sha256(p)!=expected:raise ValueError('Pinned data checksum mismatch: '+name)
    if a.prior.is_symlink() or sha256(a.prior)!='c4fd68f81261b63fddae1508b1dc8bf489c6048ee181af3fa1798377b54ecfff':raise ValueError('Prior config mismatch')
    verify_independent_base(Path('/agent/workspace/recovery/candidate'))
    if a.base.resolve()!=Path('/agent/workspace/recovery/pretext-base').resolve() or a.base.is_symlink():raise ValueError('Unexpected pretext base')
    for n,h in dict(BASE,**{'source-archive.zip':BASE_ARCHIVE_HASH}).items():
        p=a.base/n
        if p.is_symlink() or sha256(p)!=h:raise ValueError('Pretext base checksum mismatch: '+n)


def make_data(a):
    prevalidate_inputs(a)
    _,roots,internal,dev,_,_=inputs(a.data,get_json(a.prior))
    if row_digest(roots)!=ROOTS_HASH:raise ValueError('Historical train-root identity differs')
    model,tok,_=load_bundle(a.base);del model
    enc=lambda rows:list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]))
    train,valid=enc(roots),enc(internal)
    return roots,internal,dev,train,valid


def verify_anchor(cache,info,root_hash):
    if sha256(cache)!=ANCHOR_HASH or info.get('sha256')!=ANCHOR_HASH or info.get('rows_sha256')!=ROOTS_HASH or root_hash!=ROOTS_HASH or info.get('source')!=BASE['model.safetensors'] or info.get('shape')!=[6047,2] or info.get('source_archive_sha256')!=BASE_ARCHIVE_HASH or info.get('first_tensor_sha256')!=ANCHOR_TENSOR_HASH or info.get('second_tensor_sha256')!=ANCHOR_TENSOR_HASH:
        raise ValueError('Frozen anchor does not match the predeclared twice-verified local digest')


def lock(a,roots,internal,train):
    output_guard(a)
    prevalidate_inputs(a)
    for n,h in BASE.items():
        if sha256(a.base/n)!=h:raise ValueError('Fixed pretext research model changed: '+n)
    if sha256(a.base/'source-archive.zip')!=BASE_ARCHIVE_HASH:raise ValueError('Prior pretext source archive changed')
    allowed={'sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev',SHARD}
    actual={str(p.relative_to(a.data)) for p in a.data.rglob('*') if p.is_file()}
    if actual!=allowed:raise ValueError('Data directory must contain only the exact pinned train/dev files')
    if sha256(Path('/agent/workspace/recovery/replicate-run/freeze.json'))!='eb323e0c7b5b259069477f68dc9d5f71203f0b01ccbcacd4c7757145bd234b51':raise ValueError('Prior replication freeze changed')
    for p in ('sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev'):
        if sha256(a.data/p)!=HASHES[Path(p).name]:raise ValueError('SST source mismatch: '+p)
    if sha256(a.data/SHARD)!=SHARD_SHA:raise ValueError('Training parquet mismatch')
    if sha256(a.control/'freeze.json')!=PRIOR_FREEZE:raise ValueError('Prior control freeze changed')
    cache=a.out/'anchor.safetensors';info=get_json(a.out/'anchor.json')
    verify_anchor(cache,info,row_digest(roots))
    plans={str(seed):digest(batches(train,CONFIG['batch'],seed)) for seed in CONFIG['seeds']}
    identity=dict(protocol=CONFIG,base=BASE,prior_control_freeze=PRIOR_FREEZE,
                  prior_replication_freeze='eb323e0c7b5b259069477f68dc9d5f71203f0b01ccbcacd4c7757145bd234b51',
                  source=source_hashes(),prior_config=sha256(a.prior),runtime=runtime(),
                  dataset={p:sha256(a.data/p) for p in ('sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev',SHARD)},
                  training_root_sha256=row_digest(roots),internal_sha256=row_digest(internal),
                  anchor_sha256=ANCHOR_HASH,base_source_archive_sha256=BASE_ARCHIVE_HASH,anchor_verification='two deterministic training-root forwards matched exactly',
                  batch_plan_sha256=plans,n_roots=len(roots),n_internal=len(internal),
                  origin='separately random-init 192-wide student, unlabeled IMDb train-text pretraining, SST-trained expanded-E3 checkpoint selected on reused train-internal, inherited pretrained DistilBERT supervision and WordPiece',
                  dev_input_note='dev texts read for historical overlap exclusion; no dev scores for training or freeze',
                  original_test_opened=False)
    p=a.out/'lock.json'
    if p.exists():
        if get_json(p)!=identity:raise ValueError('Locked inputs, source or runtime changed')
    else:put_json(p,identity)
    return identity


def checkpoint_identity(state,arm,seed,lock_hash,plan_hash,updates):
    expected=dict(arm=arm,seed=seed,lock_sha256=lock_hash,plan_sha256=plan_hash,total_updates=updates)
    if any(state.get(k)!=v for k,v in expected.items()):raise ValueError('Checkpoint identity mismatch')
    j=state.get('next_batch')
    if not isinstance(j,int) or not 0<=j<=updates or len(state.get('rng_trace',[]))!=j:raise ValueError('Invalid checkpoint position or trace')
    return expected


def write_checkpoint(root,state):
    root.mkdir(parents=True,exist_ok=True);j=state['next_batch'];name=f'step-{j:04d}'
    final=root/name;pending=root/(name+'.pending')
    if final.exists():raise ValueError('Checkpoint step already exists')
    if pending.exists():os.replace(pending,root/(name+'.interrupted-'+str(time.time_ns())))
    pending.mkdir();p=pending/'state.pt'
    with p.open('wb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    meta=dict(sha256=sha256(p),arm=state['arm'],seed=state['seed'],lock_sha256=state['lock_sha256'],
              plan_sha256=state['plan_sha256'],total_updates=state['total_updates'],next_batch=j)
    put_json(pending/'checkpoint.json',meta);os.replace(pending,final)


def load_latest_checkpoint(root,arm,seed,lock_hash,plan_hash,updates):
    if not root.exists():return None,None
    candidates=sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith('step-') and p.name[5:].isdigit())
    if not candidates:return None,None
    folder=candidates[-1];p=folder/'state.pt';meta=get_json(folder/'checkpoint.json')
    if sha256(p)!=meta.get('sha256'):raise ValueError('Checkpoint payload digest mismatch')
    state=torch.load(p,map_location='cpu',weights_only=True)
    checkpoint_identity(state,arm,seed,lock_hash,plan_hash,updates)
    for k in ('arm','seed','lock_sha256','plan_sha256','total_updates','next_batch'):
        if meta.get(k)!=state.get(k):raise ValueError('Checkpoint external identity mismatch')
    if folder.name!=f"step-{state['next_batch']:04d}":raise ValueError('Checkpoint directory mismatch')
    return state,meta['sha256']


def validate_done(d,arm,seed,lock_hash,plan_hash,updates):
    r=get_json(d/'done.json')
    if any(r.get(k)!=v for k,v in dict(arm=arm,seed=seed,lock_sha256=lock_hash,plan_sha256=plan_hash,updates=updates).items()):
        raise ValueError('Completed arm identity mismatch')
    if len(r['rng_trace'])!=updates or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Completed bundle or RNG trace changed')
    state,checkpoint_hash=load_latest_checkpoint(d/'checkpoints',arm,seed,lock_hash,plan_hash,updates)
    if state is None or state['next_batch']!=updates or checkpoint_hash!=r['checkpoint_sha256'] or state['rng_trace']!=r['rng_trace']:
        raise ValueError('Completed checkpoint changed')
    return r


def install_bundle(d,model,base,meta,start,total):
    bundle=d/'bundle';pending=d/'bundle.pending'
    if bundle.exists():
        if start!=total or get_json(bundle/'model.json')!=meta:raise ValueError('Unbound preexisting bundle')
        saved=load_file(str(bundle/'model.safetensors'));state=model.state_dict()
        if set(saved)!=set(state) or any(not torch.equal(saved[k],state[k].cpu()) for k in state):raise ValueError('Bundle/checkpoint mismatch')
        if sha256(bundle/'vocab.txt')!=BASE['vocab.txt']:raise ValueError('Bundle vocabulary mismatch')
    else:
        if pending.exists():os.replace(pending,d/('bundle.interrupted-'+str(time.time_ns())))
        save(pending,model,base,meta);os.replace(pending,bundle)
    return bundle


def fit(a):
    ensure_fit_allowed(a.out);roots,internal,_,train,valid=make_data(a);l=lock(a,roots,internal,train)
    if any((a.out/'arms').iterdir()) if (a.out/'arms').exists() else False:
        names={p.name for p in (a.out/'arms').iterdir() if p.is_dir()}
        if not names<=EXPECTED_ARMS:raise ValueError('Unknown existing arm')
    anchor=load_file(str(a.out/'anchor.safetensors'))['logits']
    if tuple(anchor.shape)!=(len(train),2) or not torch.isfinite(anchor).all():raise ValueError('Anchor shape or values invalid')
    lhash=sha256(a.out/'lock.json')
    for seed in CONFIG['seeds']:
      plan=batches(train,CONFIG['batch'],seed);phash=l['batch_plan_sha256'][str(seed)]
      if digest(plan)!=phash or len(plan)!=63:raise ValueError('Unexpected batch plan')
      for arm in CONFIG['arms']:
        d=a.out/'arms'/f'{arm}-{seed}';d.mkdir(parents=True,exist_ok=True);done=d/'done.json';resume=d/'checkpoints'
        if done.exists():validate_done(d,arm,seed,lhash,phash,len(plan));print('skip verified complete',arm,seed,flush=True);continue
        seed_all(seed);model,_,meta=load_bundle(a.base);model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'],fused=True)
        start=0;spent=0.;sums=[0.,0.];trace=[]
        state,_=load_latest_checkpoint(resume,arm,seed,lhash,phash,len(plan))
        if state is not None:
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
            torch.random.set_rng_state(state['rng']);start=state['next_batch'];spent=state['seconds'];sums=state['sums'];trace=state['rng_trace']
            print('resume',arm,seed,'batch',start,flush=True)
        views=[]
        hook=model.classifier[0].register_forward_hook(lambda m,i,o:views.append(o))
        start_time=time.monotonic()
        try:
          for j,ix in enumerate(plan):
            if j<start:continue
            trace.append(hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest())
            ids,mask,y=tensor_batch(train,ix);opt.zero_grad(set_to_none=True)
            out_a=model(ids,mask);out_b=model(ids,mask)
            if len(views)!=2:raise RuntimeError('Expected exactly two representation views')
            v1,v2=views;views.clear()
            loss,contrast=objective(out_a,out_b,y,anchor[ix],v1,v2,0. if arm=='sham' else CONFIG['instance_weight'])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            sums[0]+=float(loss.detach());sums[1]+=float(contrast.detach())
            if (j+1)%CONFIG['checkpoint_every']==0 or j+1==len(plan):
                st=dict(arm=arm,seed=seed,lock_sha256=lhash,plan_sha256=phash,total_updates=len(plan),
                        next_batch=j+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),
                        rng_trace=trace,seconds=spent+time.monotonic()-start_time,sums=sums)
                write_checkpoint(resume,st);print(arm,seed,'batch',j+1,'/',len(plan),flush=True)
        finally:hook.remove()
        scores=evaluate(model,valid,CONFIG['batch'])
        meta=dict(meta,research=dict(stage='adaptive cross-lineage pretext student instance replication',arm=arm,seed=seed,
                   base_weights_sha256=BASE['model.safetensors'],teacher='frozen separately random-initialized, SST-trained pretext expanded-E3 student; inherits pretrained SST2 DistilBERT'))
        install_bundle(d,model,a.base,meta,start,len(plan))
        final_state,checkpoint_hash=load_latest_checkpoint(resume,arm,seed,lhash,phash,len(plan))
        if final_state is None or final_state['next_batch']!=len(plan):raise ValueError('Missing final checkpoint')
        result=dict(arm=arm,seed=seed,lock_sha256=lhash,plan_sha256=phash,updates=len(plan),internal=scores,checkpoint_sha256=checkpoint_hash,
                    mean_objective=sums[0]/len(plan),mean_instance_loss=sums[1]/len(plan),rng_trace=trace,
                    seconds=spent+time.monotonic()-start_time,peak_process_rss_mib=rss_mb(),bundle_sha256=hashes(d/'bundle'))
        put_json(done,result);print('complete',arm,seed,'internal',scores['accuracy'],flush=True)


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():raise ValueError('Already frozen or dev opened')
    roots,internal,_,train,_=make_data(a);l=lock(a,roots,internal,train);lhash=sha256(a.out/'lock.json')
    dirs={p.name for p in (a.out/'arms').iterdir() if p.is_dir()}
    if dirs!=EXPECTED_ARMS:raise ValueError('Missing or unexpected arms')
    records=[]
    for seed in CONFIG['seeds']:
      pair=[]
      for arm in CONFIG['arms']:
        d=a.out/'arms'/f'{arm}-{seed}';pair.append(validate_done(d,arm,seed,lhash,l['batch_plan_sha256'][str(seed)],63))
      if pair[0]['rng_trace']!=pair[1]['rng_trace']:raise ValueError('Paired dropout RNG traces differ')
      records.extend(pair)
    treatment=[r for r in records if r['arm']=='instance']
    selected=sorted(treatment,key=lambda r:(-r['internal']['accuracy'],r['internal']['loss'],r['seed']))[0]
    f=dict(lock_sha256=lhash,arms=records,exploratory_nominee=dict(arm='instance',seed=selected['seed']),
           rule='reused train-internal accuracy then loss then seed',independent_evaluation_nominee='unchanged seed201',
           original_test_opened=False,adaptive_after_prior_dev=True)
    put_json(a.out/'freeze.json',f);print('frozen',sha256(a.out/'freeze.json'),'nominee',selected['seed'],flush=True)


@torch.inference_mode()
def predict(model,data):
    model.eval();out=torch.empty((len(data),2))
    for ix in batches(data,CONFIG['batch']):
        ids,mask,_=tensor_batch(data,ix);out[ix]=model(ids,mask)
    return out


def prediction_file(a,record,data,dev_hash):
    name=f"{record['arm']}-{record['seed']}";d=a.out/'arms'/name/'bundle';root=a.out/'dev';root.mkdir(exist_ok=True)
    final=root/name;pending=root/(name+'.pending')
    def read_bound(folder):
        p=folder/'prediction.json';h=folder/'sha256.txt'
        if not p.is_file() or not h.is_file() or h.read_text().strip()!=sha256(p):raise ValueError('Incomplete or changed prediction cache')
        r=get_json(p)
        if r['name']!=name or r['model_sha256']!=sha256(d/'model.safetensors') or r['dev_rows_sha256']!=dev_hash or len(r['predictions'])!=len(data):
            raise ValueError('Prediction identity mismatch')
        if set(r['predictions'])-{0,1}:raise ValueError('Invalid cached predictions')
        correct=sum(int(p==y) for p,(_,y) in zip(r['predictions'],data))
        if r['correct']!=correct:raise ValueError('Cached prediction metric mismatch')
        return r
    if final.exists():return read_bound(final)
    if pending.exists():
        try:r=read_bound(pending)
        except (ValueError,KeyError,TypeError):
            os.replace(pending,root/(name+'.interrupted-'+str(time.time_ns())))
        else:
            os.replace(pending,final);return r
    pending.mkdir()
    model,_,_=load_bundle(d);logits=predict(model,data);pred=logits.argmax(-1).tolist()
    labels=torch.tensor([v for _,v in data]);r=dict(name=name,predictions=pred,n=len(data),correct=int((torch.tensor(pred)==labels).sum()),
           accuracy=float((torch.tensor(pred)==labels).float().mean()),cross_entropy=float(F.cross_entropy(logits,labels)),
           model_sha256=sha256(d/'model.safetensors'),dev_rows_sha256=dev_hash)
    p=pending/'prediction.json';put_json(p,r);(pending/'sha256.txt').write_text(sha256(p)+'\n')
    read_bound(pending);os.replace(pending,final)
    return r


def validate_frozen_arms(out,f,l):
    if len(f['arms'])!=4 or {f"{r['arm']}-{r['seed']}" for r in f['arms']}!=EXPECTED_ARMS:raise ValueError('Frozen arm identities changed')
    for r in f['arms']:
        d=out/'arms'/f"{r['arm']}-{r['seed']}"
        current=validate_done(d,r['arm'],r['seed'],f['lock_sha256'],l['batch_plan_sha256'][str(r['seed'])],63)
        if current!=r or hashes(d/'bundle')!=r['bundle_sha256']:raise ValueError('Current arm differs from frozen record')


def dev(a):
    if not (a.out/'freeze.json').exists():raise ValueError('Freeze required before development scoring')
    roots,internal,rows,train,_=make_data(a);l=lock(a,roots,internal,train);f=get_json(a.out/'freeze.json');fh=sha256(a.out/'freeze.json')
    if f['lock_sha256']!=sha256(a.out/'lock.json'):raise ValueError('Freeze/lock mismatch')
    validate_frozen_arms(a.out,f,l)
    dev_hash=row_digest(rows);marker=dict(freeze_sha256=fh,dev_rows_sha256=dev_hash,split='original repeatedly reused SST development',original_test_opened=False)
    mp=a.out/'dev-opened.json'
    if mp.exists():
        if get_json(mp)!=marker:raise ValueError('Dev marker mismatch')
    else:put_json(mp,marker)
    _,tok,_=load_bundle(a.base);data=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows])
    vals={r['arm']+'-'+str(r['seed']):prediction_file(a,r,data,dev_hash) for r in f['arms']}
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))};gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups)
    differences=[];paired=[]
    for seed in CONFIG['seeds']:
        t=np.array(vals[f'instance-{seed}']['predictions'])==gold;c=np.array(vals[f'sham-{seed}']['predictions'])==gold
        diff=t.astype(float)-c.astype(float);differences.append(diff)
        paired.append(dict(seed=seed,instance_minus_sham=float(diff.mean()),corrected=int((diff>0).sum()),newly_wrong=int((diff<0).sum())))
    means=np.mean(np.stack(differences),axis=0);sums=np.bincount(gid,weights=means,minlength=ng);counts=np.bincount(gid,minlength=ng)
    rng=np.random.default_rng(CONFIG['bootstrap_seed']);samples=[]
    for _ in range(CONFIG['bootstrap_replicates']):
        ix=rng.integers(0,ng,size=ng);samples.append(sums[ix].sum()/counts[ix].sum())
    result=dict(freeze_sha256=fh,adaptive_after_prior_dev=True,split=marker['split'],
                results={k:{x:y for x,y in v.items() if x!='predictions'} for k,v in vals.items()},paired=paired,
                primary_mean_instance_minus_sham=float(means.mean()),paired_group_bootstrap_95=np.quantile(samples,[.025,.975]).tolist(),
                uncertainty_note='Fixed two seeds and repeatedly reused dev; descriptive only, not independent validation',original_test_opened=False)
    rp=a.out/'report.json'
    if rp.exists():
        if get_json(rp)!=result:raise ValueError('Existing final report differs')
    else:put_json(rp,result)
    print(json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','freeze','dev'])
    for n in ('data','base','out','prior','control'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1);output_guard(a)
    with writer(a.out):{'fit':fit,'freeze':freeze,'dev':dev}[a.stage](a)

if __name__=='__main__':main()
