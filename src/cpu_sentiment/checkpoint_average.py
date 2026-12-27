"""Post-hoc equal weight average of two frozen same-trajectory checkpoints."""
import argparse,json,os,time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from zipfile import ZipFile
import numpy as np
import torch
from safetensors.torch import load_file
from . import phrase_symmetric_train as prior,phrase_symmetric_data as sym,instance_transfer as h
from .data import sha256
from .kd_cache import teacher_tokens
from .model import load_bundle
from .repr_data import inputs
from .scratch_data import key,SHARD
from .scratch_plus import hashes
from .util import cpu,get_json,put_json,rss_mb

ROOT=Path('/agent/workspace/recovery');OLD=ROOT/'matched-run';OUT=ROOT/'average-run'
FREEZE='4e3d1b14a24bf13bec3694ab534498d39534832207682fdc675aebf4915d6f78'
LOCK='31222a9a5f0083dba6e5e3ccef1b1d009d0c58e895be0ea3d9c81cb24de15f2b'
NAMES=('old-461','broad-461','old-467','broad-467')
ARCHIVES={'sst-symmetric-screen-source-report.zip':'eb1f43c116dd7a4c687c8ba1d89610d855f86e62061b3abc15103faafa916c49',
          'sst-symmetric-screen-intermediate-seed461.zip':'3e5b430c14fc6b42f8ebfa74f804d5db532d30f9dc93726a590f21619045a747',
          'sst-symmetric-screen-intermediate-seed467.zip':'0f48f29fa698ed2ff938e1469b2e0188e5b2c2c4b0c2aa37e5d360c545923e1f'}


def zip_sha(path,name):
    import hashlib
    h=hashlib.sha256()
    with ZipFile(path) as z, z.open(name) as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify_prior_archives():
    release=ROOT/'matched-release'
    for name,expected in ARCHIVES.items():
        if sha256(release/name)!=expected:raise ValueError('Prior released archive changed: '+name)
    source=release/'sst-symmetric-screen-source-report.zip'
    for name in NAMES:
        for n in ('prediction.json','sha256.txt'):
            path=OLD/'dev'/name/n;member=f'matched-run/dev/{name}/{n}'
            if zip_sha(source,member)!=sha256(path):raise ValueError('Control cache differs from previously published result archive')
        seed=name.rsplit('-',1)[1];z=release/f'sst-symmetric-screen-intermediate-seed{seed}.zip'
        for n in ('state.pt','checkpoint.json'):
            path=OLD/'arms'/name/'checkpoints/step-0016'/n;member=f'matched-run/arms/{name}/checkpoints/step-0016/{n}'
            if zip_sha(z,member)!=sha256(path):raise ValueError('Intermediate checkpoint differs from released archive')


def average_states(left,right):
    if set(left)!=set(right):raise ValueError('Checkpoint state keys differ')
    result={}
    for k in left:
        a,b=left[k],right[k]
        if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor) or a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('Tensor mismatch: '+k)
        if a.is_floating_point():
            if a.dtype not in (torch.float16,torch.bfloat16,torch.float32):raise ValueError('Unsupported floating dtype: '+k)
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite input: '+k)
            v=((a.to(torch.float64)+b.to(torch.float64))*.5).to(a.dtype)
            if not torch.isfinite(v).all():raise ValueError('Nonfinite average: '+k)
            result[k]=v
        else:
            if not torch.equal(a,b):raise ValueError('Nonfloating buffer changed: '+k)
            result[k]=a.clone()
    return result


def checkpoint(name,step,record,lock):
    d=OLD/'arms'/name/'checkpoints'/f'step-{step:04d}';meta=get_json(d/'checkpoint.json');p=d/'state.pt'
    if sha256(p)!=meta.get('sha256'):raise ValueError('Checkpoint hash mismatch')
    state=torch.load(p,map_location='cpu',weights_only=True);arm,seed=name.rsplit('-',1)
    h.checkpoint_identity(state,arm,int(seed),LOCK,lock['batch_plan_sha256'][seed],24)
    for k in ('arm','seed','lock_sha256','plan_sha256','total_updates','next_batch'):
        if meta.get(k)!=state.get(k):raise ValueError('Checkpoint metadata mismatch')
    if state['next_batch']!=step:raise ValueError('Wrong checkpoint step')
    return state


def prior_args(a):
    return SimpleNamespace(**{**vars(a),'out':OLD})


def verify_prior(a):
    if a.out.resolve()!=OUT.resolve() or a.out.is_symlink():raise ValueError('Wrong output path')
    expected={'data':ROOT/'data','base':ROOT/'candidate','tree_a':ROOT/'tree-data/tree-a.txt','tree_b':ROOT/'tree-data/tree-b.txt',
              'prior':Path(__file__).parents[2]/'configs/repr-prespecified.json','config':Path(__file__).parents[2]/'configs/research-phrase-target-v1.json','teacher':ROOT/'teacher'}
    for n,p in expected.items():
        if getattr(a,n).resolve()!=p.resolve() or getattr(a,n).is_symlink():raise ValueError('Wrong input path: '+n)
    if sha256(OLD/'freeze.json')!=FREEZE or sha256(OLD/'lock.json')!=LOCK:raise ValueError('Prior freeze changed')
    verify_prior_archives()
    prior.sym.validate_precommit(prior_args(a));prior.validate_selection_proof(OLD)
    f=get_json(OLD/'freeze.json');lock=get_json(OLD/'lock.json')
    if f['lock_sha256']!=LOCK or {f"{r['arm']}-{r['seed']}" for r in f['arms']}!=set(NAMES):raise ValueError('Prior arm inventory mismatch')
    for rec in f['arms']:
        d=OLD/'arms'/f"{rec['arm']}-{rec['seed']}";seed=str(rec['seed'])
        if prior.validate_done(d,rec['arm'],rec['seed'],LOCK,lock['batch_plan_sha256'][seed],24)!=rec:raise ValueError('Prior done changed')
        checkpoint(f"{rec['arm']}-{seed}",16,rec,lock)
    return f,lock


def sources():
    study=Path(__file__).parents[2]
    src={str(p.relative_to(study)):sha256(p) for p in sorted((study/'src/cpu_sentiment').glob('*.py'))}
    src.update({str(p.relative_to(study)):sha256(p) for p in sorted((study/'tests').glob('test_*.py'))})
    for n in ('configs/repr-prespecified.json','configs/research-phrase-target-v1.json','docs/research/SST_CHECKPOINT_AVERAGE_DESIGN.md'):
        src[n]=sha256(study/n)
    for n in get_json(OLD/'precommit.json')['sources']:
        src[n]=sha256(study/n)
    return src


def protocol(a):
    if {p.name for p in a.out.iterdir()}!={'.writer.lock'}:raise ValueError('Unexpected existing protocol output; preserve')
    f,lock=verify_prior(a);src=sources()
    paths=[*['matched-release/'+n for n in sorted(ARCHIVES)],'matched-run/freeze.json','matched-run/lock.json','matched-run/precommit.json','matched-run/selection.json',
           'matched-run/precommit.zip','matched-run/precommit-public.zip','matched-run/precommit-proof.json',
           'matched-run/selection.zip','matched-run/selection-public.zip','matched-run/selection-proof.json','matched-run/selection-lock.json',
           'candidate/model.safetensors','candidate/model.json','candidate/vocab.txt','candidate/freeze.json',
           'tree-data/tree-a.txt','tree-data/tree-b.txt',
           *['data/'+n for n in ('sst/stsa.binary.train','sst/stsa.fine.train','sst/stsa.binary.dev','sst/stsa.fine.dev',SHARD)],
           *['coverage-run/'+n for n in sym.EXPECTED],
           *['teacher/'+n for n in sorted(sym.cache.ASSETS)],
           'phrase-run-v2/freeze.json','phrase-run-v2/lock.json','phrase-run-v2/teacher.safetensors','phrase-run-v2/teacher.json','phrase-run-v2/anchor.safetensors',
           'coverage-run/feasibility.json','coverage-run/amended-feasibility.json','coverage-run/reduced-feasibility.json','coverage-run/teacher-broad.json']
    paths += list(get_json(OLD/'precommit.json')['inputs'])
    for name in NAMES:
        paths += [f'matched-run/arms/{name}/done.json',f'matched-run/dev/{name}/prediction.json',f'matched-run/dev/{name}/sha256.txt']
        for n in ('model.json','model.safetensors','vocab.txt'):paths.append(f'matched-run/arms/{name}/bundle/{n}')
        for step in (16,24):
            for n in ('state.pt','checkpoint.json'):paths.append(f'matched-run/arms/{name}/checkpoints/step-{step:04d}/{n}')
    ident=dict(study='two-checkpoint-equal-weight-average-v1',base_commit='5f2e01335e2dd8de38516bb241c63e19dee32cd4',runtime=sym.runtime(),sources=src,
        inputs={n:sha256(ROOT/n) for n in paths},prior_freeze=FREEZE,prior_lock=LOCK,checkpoints=[16,24],weights=[.5,.5],
        seeds=[461,467],arms=['old','broad'],original_test_opened=False,
        caveat='Public protocol after prior repeatedly reused dev results; not blind or independently timestamped preregistration.')
    put_json(a.out/'protocol.json',ident);print('protocol_sha256',sha256(a.out/'protocol.json'),flush=True)


def validate_protocol(a):
    f,lock=verify_prior(a);p=get_json(a.out/'protocol.json');proof=get_json(a.out/'protocol-proof.json')
    if not proof.get('public_download_verified') or not sym.valid_public_url(proof.get('share_url','')):raise ValueError('No public protocol proof')
    if proof['protocol_sha256']!=sha256(a.out/'protocol.json') or proof['archive_sha256']!=sha256(a.out/'protocol.zip') or proof['archive_sha256']!=sha256(a.out/'protocol-public.zip'):raise ValueError('Public protocol proof mismatch')
    study=Path(__file__).parents[2]
    with ZipFile(a.out/'protocol.zip') as z:
        expected={'protocol.json'}|{'overlay/'+name for name in p['sources']}
        if set(z.namelist())!=expected or z.read('protocol.json')!=(a.out/'protocol.json').read_bytes():raise ValueError('Protocol archive inventory mismatch')
        for name in p['sources']:
            if z.read('overlay/'+name)!=(study/name).read_bytes():raise ValueError('Protocol source archive mismatch: '+name)
    if p['sources']!=sources():raise ValueError('Source inventory or content changed')
    for name,value in p['inputs'].items():
        if sha256(ROOT/name)!=value:raise ValueError('Input changed: '+name)
    if p['study']!='two-checkpoint-equal-weight-average-v1' or p['runtime']!=sym.runtime() or p['prior_freeze']!=FREEZE or p['checkpoints']!=[16,24] or p['weights']!=[.5,.5]:raise ValueError('Protocol changed')
    return f,lock


def check_inventory(out,stage):
    allowed={'.writer.lock','protocol.json','protocol.zip','protocol-public.zip','protocol-proof.json','arms','freeze.json','dev-opened.json','dev','report.json'}
    if any(p.is_symlink() for p in out.iterdir()) or not {p.name for p in out.iterdir()}<=allowed:raise ValueError('Unexpected output entry')
    if stage in ('build','freeze') and any((out/n).exists() for n in ('dev','dev-opened.json','report.json')):raise ValueError('Unexpected dev evidence before freeze')
    if (out/'dev').exists() and not (out/'dev-opened.json').exists():raise ValueError('Unbound dev directory')
    if (out/'report.json').exists() and not (out/'dev-opened.json').exists():raise ValueError('Unbound report')
    folder=out/'arms'
    if folder.exists():
        if not {p.name for p in folder.iterdir()}<=set(NAMES):raise ValueError('Unexpected arm directory')
        for d in folder.iterdir():
            if d.is_symlink() or not d.is_dir() or not {p.name for p in d.iterdir()}<={'bundle','done.json'}:raise ValueError('Unexpected arm entry')
            bundle=d/'bundle'
            if bundle.exists() and (bundle.is_symlink() or {p.name for p in bundle.iterdir()}!={'model.json','model.safetensors','vocab.txt'}):raise ValueError('Unexpected bundle inventory')
    if (out/'dev').exists() and not {p.name for p in (out/'dev').iterdir()}<=set(NAMES):raise ValueError('Unexpected dev cache entry')


def derived_meta(base_meta,rec):
    return dict(base_meta,research=dict(stage='two checkpoint weight average',arm=rec['arm'],seed=rec['seed'],
        source_freeze_sha256=FREEZE,steps=[16,24],weights=[.5,.5],optimizer_state='none for average; source checkpoints preserved',
        lineage='random-initialized student lineage with inherited pretrained SST2 DistilBERT teacher supervision and WordPiece'))


def check_bundle_identity(bundle,base,rec):
    if get_json(bundle/'model.json')!=derived_meta(get_json(base/'model.json'),rec):raise ValueError('Derived configuration mismatch')
    if sha256(bundle/'vocab.txt')!=sha256(base/'vocab.txt'):raise ValueError('Derived vocabulary mismatch')


def build(a):
    h.ensure_fit_allowed(a.out);check_inventory(a.out,'build');f,lock=validate_protocol(a);folder=a.out/'arms';expected=set(NAMES)
    if folder.exists() and not {p.name for p in folder.iterdir()}<=expected:raise ValueError('Unexpected arm directory')
    for rec in f['arms']:
        name=f"{rec['arm']}-{rec['seed']}";d=folder/name;d.mkdir(parents=True,exist_ok=True);done=d/'done.json';start=time.monotonic()
        if done.exists():
            current=get_json(done)
            if hashes(d/'bundle')!=current['bundle_sha256'] or current['protocol_sha256']!=sha256(a.out/'protocol.json'):raise ValueError('Completed average changed')
            check_bundle_identity(d/'bundle',a.base,rec)
            print('skip completed',name,flush=True);continue
        left=checkpoint(name,16,rec,lock);right=checkpoint(name,24,rec,lock)
        saved=load_file(str(OLD/'arms'/name/'bundle/model.safetensors'))
        if set(right['model'])!=set(saved) or any(not torch.equal(right['model'][k],saved[k]) for k in saved):raise ValueError('Final checkpoint differs from prior bundle')
        averaged=average_states(left['model'],right['model']);model,_,meta=load_bundle(a.base);model.load_state_dict(averaged,strict=True)
        if any(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in model.modules()):raise ValueError('Batchnorm recalibration undefined')
        meta=derived_meta(meta,rec)
        bundle=d/'bundle';pending=d/'bundle.pending'
        if bundle.exists():
            local=load_file(str(bundle/'model.safetensors'))
            if get_json(bundle/'model.json')!=meta or set(local)!=set(averaged) or any(not torch.equal(local[k],averaged[k]) for k in averaged):raise ValueError('Unbound existing bundle')
        else:
            if pending.exists():os.replace(pending,d/('bundle.interrupted-'+str(time.time_ns())))
            h.save(pending,model,a.base,meta);os.replace(pending,bundle)
        check_bundle_identity(bundle,a.base,rec)
        put_json(done,dict(arm=rec['arm'],seed=rec['seed'],protocol_sha256=sha256(a.out/'protocol.json'),
             source_steps=[16,24],bundle_sha256=hashes(bundle),seconds=time.monotonic()-start,peak_process_rss_mib=rss_mb()))
        print('built',name,flush=True)


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():raise ValueError('Already frozen or dev opened')
    check_inventory(a.out,'freeze');f,lock=validate_protocol(a)
    if {p.name for p in (a.out/'arms').iterdir()}!=set(NAMES):raise ValueError('Wrong arm inventory')
    records=[]
    for rec in f['arms']:
        name=f"{rec['arm']}-{rec['seed']}";d=a.out/'arms'/name;r=get_json(d/'done.json')
        if r['protocol_sha256']!=sha256(a.out/'protocol.json') or r['bundle_sha256']!=hashes(d/'bundle'):raise ValueError('Derived model identity changed')
        check_bundle_identity(d/'bundle',a.base,rec)
        left=checkpoint(name,16,rec,lock);right=checkpoint(name,24,rec,lock);expected=average_states(left['model'],right['model']);actual=load_file(str(d/'bundle/model.safetensors'))
        if set(actual)!=set(expected) or any(not torch.equal(actual[k],expected[k]) for k in actual):raise ValueError('Derived tensors differ from average')
        records.append(r)
    put_json(a.out/'freeze.json',dict(protocol_sha256=sha256(a.out/'protocol.json'),arms=records,independent_evaluation_nominee='unchanged seed201',
        primary='mean average-minus-final binary accuracy across four continuations',original_test_opened=False,adaptive_after_prior_dev=True))
    print('freeze',sha256(a.out/'freeze.json'),flush=True)


def controls(rows,dh):
    gold=np.array([r.label for r in rows]);out={}
    for name in NAMES:
        p=OLD/'dev'/name/'prediction.json';ctrl=get_json(p)
        if ((OLD/'dev'/name/'sha256.txt').read_text().strip()!=sha256(p) or ctrl['name']!=name or ctrl['dev_rows_sha256']!=dh
            or ctrl['model_sha256']!=sha256(OLD/'arms'/name/'bundle/model.safetensors')
            or ctrl['n']!=len(rows) or len(ctrl['predictions'])!=len(rows) or set(ctrl['predictions'])-{0,1}):
            raise ValueError('Old dev cache mismatch: '+name)
        correct=int((np.array(ctrl['predictions'])==gold).sum())
        if ctrl['correct']!=correct or abs(ctrl['accuracy']-correct/len(rows))>1e-6:raise ValueError('Old dev cache metrics mismatch: '+name)
        out[name]=ctrl
    return out


def dev(a):
    if not (a.out/'freeze.json').exists():raise ValueError('Freeze required before dev scoring')
    check_inventory(a.out,'dev');oldf,oldlock=validate_protocol(a);f=get_json(a.out/'freeze.json');fh=sha256(a.out/'freeze.json')
    if f['protocol_sha256']!=sha256(a.out/'protocol.json') or {f"{x['arm']}-{x['seed']}" for x in f['arms']}!=set(NAMES):raise ValueError('Freeze mismatch')
    for rec in f['arms']:
        d=a.out/'arms'/f"{rec['arm']}-{rec['seed']}"
        if get_json(d/'done.json')!=rec or hashes(d/'bundle')!=rec['bundle_sha256']:raise ValueError('Frozen bundle changed')
        check_bundle_identity(d/'bundle',a.base,rec)
    _,roots,internal,rows,_,_=inputs(a.data,get_json(a.prior));dh=h.row_digest(rows)
    # Validate all previously published controls before any new dev prediction.
    prior_controls=controls(rows,dh)
    marker=dict(freeze_sha256=fh,dev_rows_sha256=dh,split='original repeatedly reused SST dev',original_test_opened=False)
    mp=a.out/'dev-opened.json'
    if mp.exists():
        if get_json(mp)!=marker:raise ValueError('Dev marker mismatch')
    else:put_json(mp,marker)
    _,tok,_=load_bundle(a.base);samples=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows]);vals={};pairs=[];diffs=[]
    for rec in f['arms']:
        name=f"{rec['arm']}-{rec['seed']}";z=h.prediction_file(a,rec,samples,dh);ctrl=prior_controls[name]
        x=np.array(z['predictions'])==gold;y=np.array(ctrl['predictions'])==gold;d=x.astype(float)-y.astype(float);diffs.append(d)
        pairs.append(dict(name=name,average_minus_final=float(d.mean()),corrected=int((d>0).sum()),newly_wrong=int((d<0).sum())))
        vals[name]={k:v for k,v in z.items() if k!='predictions'};vals[name]['final_correct']=ctrl['correct'];vals[name]['final_accuracy']=ctrl['accuracy']
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))};gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups)
    mean=np.mean(np.stack(diffs),axis=0);sums=np.bincount(gid,weights=mean,minlength=ng);counts=np.bincount(gid,minlength=ng);cfg=get_json(a.config);rng=np.random.default_rng(cfg['bootstrap_seed']);boot=[]
    for _ in range(cfg['bootstrap_replicates']):
        ix=rng.integers(0,ng,size=ng);boot.append(sums[ix].sum()/counts[ix].sum())
    report=dict(freeze_sha256=fh,split=marker['split'],primary='binary accuracy',results=vals,paired=pairs,
      primary_mean_average_minus_final=float(mean.mean()),paired_group_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
      caveat='Two-checkpoint average, no new training; adaptive reused dev, four correlated continuations; not independent validation.',original_test_opened=False)
    p=a.out/'report.json'
    if p.exists():
        if get_json(p)!=report:raise ValueError('Report changed')
    else:put_json(p,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['protocol','build','freeze','dev'])
    for n in ('data','base','tree-a','tree-b','out','prior','teacher','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1)
    with h.writer(a.out):{'protocol':protocol,'build':build,'freeze':freeze,'dev':dev}[a.stage](a)
if __name__=='__main__':main()
