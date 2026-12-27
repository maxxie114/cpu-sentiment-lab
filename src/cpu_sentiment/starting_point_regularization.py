"""Adaptive seed201 starting-point L2 continuation vs frozen controls."""
import argparse,ctypes,errno,hashlib,json,math,os,platform,re,time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
import torch
from torch.nn import functional as F
from . import phrase_symmetric_train as prior,phrase_symmetric_data as sym,instance_transfer as h
from .data import sha256
from .kd_cache import digest,teacher_tokens
from .model import load_bundle
from .repr_model import distill_loss
from .repr_data import inputs
from .scratch_data import key,SHARD
from .scratch_plus import hashes,tensor_batch
from .util import cpu,get_json,put_json,rss_mb,seed_all

ROOT=Path('/agent/workspace/recovery');OLD=ROOT/'matched-run';OUT=ROOT/'l2sp-run-v2'
BASE_COMMIT='8300039993b851443c2954937e7c1fd6b98653f7'
BASE_ARCHIVE='9ccae355b7872c9cfcfbc5202283a275e01557f4325df7ec05655c886ccaf804'
FREEZE='4e3d1b14a24bf13bec3694ab534498d39534832207682fdc675aebf4915d6f78'
OLD_LOCK='31222a9a5f0083dba6e5e3ccef1b1d009d0c58e895be0ea3d9c81cb24de15f2b'
OLD_PRECOMMIT='35c8a7bf80c7fccfde1a7a9e1070e416b86685a2a5257ad21d6714756fb0a6c9'
OLD_INPUTS={'candidate/freeze.json','candidate/model.json','candidate/model.safetensors','candidate/vocab.txt',
 'coverage-run/cohorts-lock.json','coverage-run/cohorts.json','coverage-run/freeze.json','coverage-run/lock.json',
 'coverage-run/postfit-label-conflict-audit.json','coverage-run/postfit-root-overlap-audit.json','coverage-run/teacher-broad.safetensors',
 'data/sst/stsa.binary.dev','data/sst/stsa.binary.train','data/sst/stsa.fine.dev','data/sst/stsa.fine.train','data/train-00000-of-00001.parquet',
 'phrase-run-v2/anchor.safetensors','phrase-run-v2/freeze.json','phrase-run-v2/lock.json','phrase-run-v2/teacher.safetensors',
 'teacher/README.md','teacher/config.json','teacher/model.safetensors','teacher/tokenizer_config.json','teacher/vocab.txt',
 'tree-data/tree-a.txt','tree-data/tree-b.txt'}
ALPHA=0.01
NAMES=('old-461','broad-461','old-467','broad-467')
ARCHIVES={'sst-symmetric-screen-source-report.zip':'eb1f43c116dd7a4c687c8ba1d89610d855f86e62061b3abc15103faafa916c49',
          'sst-symmetric-screen-final-seed461.zip':'75d2f9245a6f47b460eb28f2fa2196a6f3ad150194242bece2f433e691d7d3a7',
          'sst-symmetric-screen-final-seed467.zip':'91ace771d026280b4102ecfa53ab175129bfae4b30e5d5b2d95a3dfa35aecb8f'}


def runtime():
    cpu_model='unavailable'
    cpuinfo=Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith('model name'):
                cpu_model=line.split(':',1)[1].strip();break
    numpy_config=json.dumps(np.__config__.show(mode='dicts'),sort_keys=True,default=str)
    return dict(sym.runtime(),scikit_learn=version('scikit-learn'),pytest=version('pytest'),
      os_system=platform.system(),os_release=platform.release(),machine=platform.machine(),cpu_model=cpu_model,
      torch_build_sha256=hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
      numpy_build_sha256=hashlib.sha256(numpy_config.encode()).hexdigest(),
      thread_env={n:os.environ.get(n) for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')})


def safe_path(root,name):
    if not isinstance(name,str) or not name or '\\' in name or Path(name).is_absolute() or Path(name).as_posix()!=name or any(p in ('.','..') for p in name.split('/')):
        raise ValueError('Unsafe or noncanonical path')
    root=Path(root)
    if root.is_symlink():raise ValueError('Symlinked root')
    p=root
    for part in name.split('/'):
        p=p/part
        if p.is_symlink():raise ValueError('Symlinked path: '+name)
    if root.resolve() not in p.resolve().parents:raise ValueError('Path escapes root')
    return p


def rename_no_replace(src,dst):
    fn=getattr(ctypes.CDLL(None,use_errno=True),'renameat2',None)
    if fn is None:raise RuntimeError('Atomic no-replace rename is unavailable')
    fn.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    fn.restype=ctypes.c_int
    if fn(-100,os.fsencode(src),-100,os.fsencode(dst),1)!=0:
        e=ctypes.get_errno();raise OSError(e,os.strerror(e),str(dst))


def preserve_interrupted(path,base=None):
    path=Path(path);base=Path(base) if base is not None else path
    if path.is_symlink() or base.parent!=path.parent:raise ValueError('Unsafe interrupted evidence')
    stamp=time.time_ns()
    for i in range(10000):
        dest=base.with_name(base.name+'.interrupted-'+str(stamp*10000+i))
        try:rename_no_replace(path,dest);return dest
        except OSError as exc:
            if exc.errno not in (errno.EEXIST,errno.ENOTEMPTY):raise
    raise RuntimeError('Could not reserve a unique interruption backup')


def parameter_reference(model):
    return {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}


def starting_point_penalty(model,reference,alpha=ALPHA):
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    if set(params)!=set(reference) or not params or alpha<0:raise ValueError('Reference parameter mismatch')
    total=None
    for name,p in params.items():
        q=reference[name]
        if p.shape!=q.shape or p.dtype!=q.dtype or q.requires_grad or not torch.isfinite(q).all():raise ValueError('Bad reference: '+name)
        part=(p-q).square().sum();total=part if total is None else total+part
    value=.5*alpha*total
    if not torch.isfinite(value):raise ValueError('Nonfinite starting-point penalty')
    return value


def zip_sha(path,name):
    hsh=hashlib.sha256()
    with ZipFile(path) as z,z.open(name) as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):hsh.update(b)
    return hsh.hexdigest()


def verify_archives():
    release=ROOT/'matched-release'
    for name,expected in ARCHIVES.items():
        if sha256(release/name)!=expected:raise ValueError('Prior released archive changed: '+name)
    source=release/'sst-symmetric-screen-source-report.zip'
    for name in NAMES:
        for n in ('prediction.json','sha256.txt'):
            p=OLD/'dev'/name/n
            if zip_sha(source,f'matched-run/dev/{name}/{n}')!=sha256(p):raise ValueError('Control prediction archive mismatch')
        seed=name.rsplit('-',1)[1];archive=release/f'sst-symmetric-screen-final-seed{seed}.zip'
        for n in ('state.pt','checkpoint.json'):
            p=OLD/'arms'/name/'checkpoints/step-0024'/n
            if zip_sha(archive,f'matched-run/arms/{name}/checkpoints/step-0024/{n}')!=sha256(p):raise ValueError('Control final optimizer archive mismatch')


def prior_args(a):return SimpleNamespace(**{**vars(a),'out':OLD})


def validate_predecessor_manifest(p):
    if not isinstance(p,dict) or not isinstance(p.get('inputs'),dict) or not isinstance(p.get('sources'),dict):raise ValueError('Malformed predecessor manifest')
    if set(p['inputs'])!=OLD_INPUTS:raise ValueError('Predecessor input inventory differs from exact allowlist')
    study=Path(__file__).parents[2]
    for n in p['inputs']:safe_path(ROOT,n)
    fixed={'configs/repr-prespecified.json','configs/research-phrase-target-v1.json',
           'docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md','scripts/build_symmetric_precommit.py'}
    for n in p['sources']:
        valid=n in fixed or re.fullmatch(r'src/cpu_sentiment/[A-Za-z0-9_]+\.py',n) or re.fullmatch(r'tests/test_[A-Za-z0-9_]+\.py',n)
        if not valid:raise ValueError('Forbidden predecessor source path')
        safe_path(study,n)
    return p


def predecessor_manifest():
    p=safe_path(OLD,'precommit.json')
    if sha256(p)!=OLD_PRECOMMIT:raise ValueError('Predecessor precommit identity changed')
    return validate_predecessor_manifest(get_json(p))


def output_guard(a):
    if a.out.resolve()!=OUT.resolve() or a.out.is_symlink() or not a.out.is_dir() or safe_path(ROOT,OUT.name).resolve()!=OUT.resolve():raise ValueError('Unexpected output path')
    lock=a.out/'.writer.lock'
    if lock.is_symlink() or (lock.exists() and not lock.is_file()):raise ValueError('Unsafe writer lock')


def check_control_inventory(f):
    if f.get('lock_sha256')!=OLD_LOCK or len(f.get('arms',[]))!=len(NAMES) or {f"{x['arm']}-{x['seed']}" for x in f['arms']}!=set(NAMES):raise ValueError('Control inventory changed')


def verify_prior(a):
    output_guard(a)
    study=Path(__file__).parents[2]
    expected={'data':ROOT/'data','base':ROOT/'candidate','tree_a':ROOT/'tree-data/tree-a.txt','tree_b':ROOT/'tree-data/tree-b.txt',
      'prior':study/'configs/repr-prespecified.json','config':study/'configs/research-phrase-target-v1.json','teacher':ROOT/'teacher'}
    for n,p in expected.items():
        if getattr(a,n).is_symlink() or getattr(a,n).resolve()!=p.resolve():raise ValueError('Wrong input path: '+n)
    # Fail before reading predecessor archives when unexpected data entries exist.
    prior.tree.validate_inputs(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    prior.tree.validate_inputs(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    predecessor_manifest()
    # Reject symlinks or path escapes for every declared input before archive hashing.
    for name in required_inputs():safe_path(ROOT,name)
    if sha256(OLD/'freeze.json')!=FREEZE or sha256(OLD/'lock.json')!=OLD_LOCK:raise ValueError('Control freeze or lock changed')
    verify_archives();b=prior_args(a);cfg,coh,roots,internal,dev,data,rootdata,valid,targets,anchor,tok=prior.setup(b)
    plock=prior.lock(b,cfg,coh,roots,internal);f=get_json(OLD/'freeze.json')
    if sha256(OLD/'lock.json')!=OLD_LOCK:raise ValueError('Control lock changed')
    check_control_inventory(f)
    for rec in f['arms']:
        d=OLD/'arms'/f"{rec['arm']}-{rec['seed']}";plan=plock['batch_plan_sha256'][str(rec['seed'])]
        if prior.validate_done(d,rec['arm'],rec['seed'],OLD_LOCK,plan,24)!=rec:raise ValueError('Frozen control changed')
    return cfg,coh,roots,internal,dev,data,rootdata,valid,targets,anchor,tok,f,plock


def sources():
    study=Path(__file__).parents[2]
    p={str(x.relative_to(study)):sha256(safe_path(study,str(x.relative_to(study)))) for x in sorted((study/'src/cpu_sentiment').glob('*.py'))}
    p.update({str(x.relative_to(study)):sha256(safe_path(study,str(x.relative_to(study)))) for x in sorted((study/'tests').glob('test_*.py'))})
    if (study/'tests/conftest.py').is_file():p['tests/conftest.py']=sha256(safe_path(study,'tests/conftest.py'))
    for n in ('configs/repr-prespecified.json','configs/research-phrase-target-v1.json','docs/research/SST_L2SP_CONTINUATION_DESIGN.md',
              'docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md','docs/research/SST_L2SP_RUNTIME.md','pyproject.toml'):
        p[n]=sha256(safe_path(study,n))
    for x in sorted(study.glob('requirements*.txt')):p[str(x.relative_to(study))]=sha256(safe_path(study,str(x.relative_to(study))))
    for n in predecessor_manifest()['sources']:p[n]=sha256(safe_path(study,n))
    return p


def required_inputs():
    names=list(predecessor_manifest()['inputs'])
    names += ['matched-run/'+x for x in ('lock.json','freeze.json','precommit.json','precommit.zip','precommit-public.zip','precommit-proof.json',
             'selection.json','selection-lock.json','selection.zip','selection-public.zip','selection-proof.json')]
    names += ['matched-release/'+n for n in ARCHIVES]
    names += ['coverage-run/'+n for n in ('teacher-broad.json','feasibility.json','amended-feasibility.json','reduced-feasibility.json')]
    names += ['phrase-run-v2/'+n for n in ('freeze.json','lock.json','teacher.safetensors','teacher.json','anchor.safetensors')]
    for name in NAMES:
        names += [f'matched-run/arms/{name}/done.json',f'matched-run/dev/{name}/prediction.json',f'matched-run/dev/{name}/sha256.txt']
        for n in ('model.json','model.safetensors','vocab.txt'):names.append(f'matched-run/arms/{name}/bundle/{n}')
        for n in ('state.pt','checkpoint.json'):names.append(f'matched-run/arms/{name}/checkpoints/step-0024/{n}')
    names.append('l2sp-pr27-base/pr27.tar.gz')
    return sorted(set(names))


def safe_put_json(path,obj):
    """Keep interrupted JSON attempts; never overwrite a completed record."""
    if path.exists() or path.is_symlink():raise ValueError('Completed JSON already exists: '+path.name)
    tmp=path.with_suffix(path.suffix+'.tmp')
    if tmp.is_symlink():raise ValueError('Symlinked interrupted JSON')
    if tmp.exists():preserve_interrupted(tmp,path)
    with tmp.open('x',encoding='utf-8') as f:
        f.write(json.dumps(obj,indent=2,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
    rename_no_replace(tmp,path)


def protocol(a):
    def allowed(n):return n in {'.writer.lock','protocol.json.tmp'} or re.fullmatch(r'protocol\.json\.interrupted-\d+',n) is not None
    if any(p.is_symlink() or not allowed(p.name) for p in a.out.iterdir()):raise ValueError('Unexpected existing output; preserve')
    cfg,coh,roots,internal,dev,data,rootdata,valid,targets,anchor,tok,f,plock=verify_prior(a)
    if sha256(ROOT/'l2sp-pr27-base/pr27.tar.gz')!=BASE_ARCHIVE:raise ValueError('Base snapshot changed')
    ident=dict(study='seed201-starting-point-penalty-v2',base_commit=BASE_COMMIT,
      base_commit_provenance='user-supplied commit; GitHub archive hash recorded; signature not independently verified',
      sources=sources(),inputs={n:sha256(safe_path(ROOT,n)) for n in required_inputs()},runtime=runtime(),alpha=ALPHA,
      reference='all trainable seed201 parameters; unnormalized squared L2',prior_freeze=FREEZE,prior_lock=OLD_LOCK,
      primary='mean paired treatment-minus-existing-control binary accuracy across four continuations',
      post_prior_dev=True,original_test_opened=False,independent_evaluation_nominee='unchanged seed201')
    safe_put_json(a.out/'protocol.json',ident);print('protocol_sha256',sha256(a.out/'protocol.json'),flush=True)


def verify_protocol(a):
    # Reject unexpected data entries before hashing any candidate input path.
    prior.tree.validate_inputs(a.data,a.base,a.tree_a,a.tree_b,a.prior)
    p=get_json(a.out/'protocol.json');proof=get_json(a.out/'protocol-proof.json')
    if not proof.get('public_download_verified') or not sym.valid_public_url(proof.get('share_url','')):raise ValueError('No public protocol proof')
    if proof['protocol_sha256']!=sha256(a.out/'protocol.json') or proof['archive_sha256']!=sha256(a.out/'protocol.zip') or proof['archive_sha256']!=sha256(a.out/'protocol-public.zip'):raise ValueError('Protocol proof mismatch')
    study=Path(__file__).parents[2]
    expected=dict(study='seed201-starting-point-penalty-v2',base_commit=BASE_COMMIT,alpha=ALPHA,prior_freeze=FREEZE,prior_lock=OLD_LOCK,
      reference='all trainable seed201 parameters; unnormalized squared L2',
      primary='mean paired treatment-minus-existing-control binary accuracy across four continuations',
      post_prior_dev=True,original_test_opened=False,independent_evaluation_nominee='unchanged seed201')
    if any(p.get(k)!=v for k,v in expected.items()) or p['sources']!=sources() or p['runtime']!=runtime() or set(p['inputs'])!=set(required_inputs()):raise ValueError('Protocol identity, source, runtime or input inventory changed')
    with ZipFile(a.out/'protocol.zip') as z:
        if set(z.namelist())!={'protocol.json'}|{'overlay/'+n for n in p['sources']} or z.read('protocol.json')!=(a.out/'protocol.json').read_bytes():raise ValueError('Protocol archive inventory mismatch')
        for n in p['sources']:
            if z.read('overlay/'+n)!=(study/n).read_bytes():raise ValueError('Protocol archive source mismatch')
    for n,v in p['inputs'].items():
        if sha256(safe_path(ROOT,n))!=v:raise ValueError('Protocol input changed: '+n)
    if p['inputs']['l2sp-pr27-base/pr27.tar.gz']!=BASE_ARCHIVE:raise ValueError('Base snapshot hash changed')
    return verify_prior(a)


def inventory(out,stage):
    allowed={'.writer.lock','protocol.json','protocol.zip','protocol-public.zip','protocol-proof.json','arms','freeze.json','dev-opened.json','dev','report.json'}
    def top_ok(n):return n in allowed or re.fullmatch(r'(protocol|freeze|dev-opened|report)\.json\.(tmp|interrupted-\d+)',n) is not None
    if any(p.is_symlink() or not top_ok(p.name) for p in out.iterdir()):raise ValueError('Unexpected study output')
    if stage in ('fit','freeze') and (any((out/n).exists() for n in ('dev','dev-opened.json','report.json')) or
      any(re.fullmatch(r'(dev-opened|report)\.json\.(tmp|interrupted-\d+)',p.name) for p in out.iterdir())):raise ValueError('Unexpected pre-freeze dev evidence')
    if stage=='fit' and any(re.fullmatch(r'freeze\.json\.(tmp|interrupted-\d+)',p.name) for p in out.iterdir()):raise ValueError('Freeze was attempted; fitting is blocked')
    if (out/'dev').exists() and not (out/'dev-opened.json').exists():raise ValueError('Unbound dev directory')
    report_present=(out/'report.json').exists() or any(re.fullmatch(r'report\.json\.(tmp|interrupted-\d+)',p.name) for p in out.iterdir())
    if report_present and not (out/'dev-opened.json').exists():raise ValueError('Unbound report')
    if (out/'arms').exists():
        if not {p.name for p in (out/'arms').iterdir()}<=set(NAMES):raise ValueError('Unknown arm')
        for d in (out/'arms').iterdir():
            def arm_entry_ok(n):return n in {'done.json','done.json.tmp','bundle','checkpoints','bundle.pending'} or re.fullmatch(r'(bundle|done\.json)\.interrupted-\d+',n) is not None
            if d.is_symlink() or not d.is_dir() or any(p.is_symlink() or not arm_entry_ok(p.name) for p in d.iterdir()):raise ValueError('Unexpected arm entry')
            b=d/'bundle'
            if b.exists() and (b.is_symlink() or {p.name for p in b.iterdir()}!={'model.json','model.safetensors','vocab.txt'}):raise ValueError('Unexpected bundle inventory')
            cp=d/'checkpoints'
            def checkpoint_entry_ok(n):return re.fullmatch(r'step-(0016|0024)(\.pending|\.interrupted-\d+)?',n) is not None
            if cp.exists() and (cp.is_symlink() or any(p.is_symlink() or not checkpoint_entry_ok(p.name) for p in cp.iterdir())):raise ValueError('Unexpected checkpoint entry; preserve for inspection')
    if (out/'dev').exists():
        def dev_entry_ok(n):return n in NAMES or any(n==x+'.pending' or re.fullmatch(re.escape(x)+r'\.interrupted-\d+',n) for x in NAMES)
        if any(p.is_symlink() or not dev_entry_ok(p.name) for p in (out/'dev').iterdir()):raise ValueError('Unexpected dev cache entry')


def write_checkpoint(root,state):
    root.mkdir(parents=True,exist_ok=True);step=state['next_batch'];name=f'step-{step:04d}'
    final=root/name;pending=root/(name+'.pending')
    if final.exists() or final.is_symlink():raise ValueError('Checkpoint step already exists')
    if pending.exists() or pending.is_symlink():preserve_interrupted(pending,final)
    pending.mkdir();p=pending/'state.pt'
    with p.open('xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    meta=dict(sha256=sha256(p),arm=state['arm'],seed=state['seed'],lock_sha256=state['lock_sha256'],
      plan_sha256=state['plan_sha256'],total_updates=state['total_updates'],next_batch=step)
    safe_put_json(pending/'checkpoint.json',meta);rename_no_replace(pending,final)


def install_bundle(d,model,base,meta,start,total):
    from safetensors.torch import load_file
    bundle=d/'bundle';pending=d/'bundle.pending'
    if bundle.exists():
        if start!=total or get_json(bundle/'model.json')!=meta:raise ValueError('Unbound preexisting bundle')
        saved=load_file(str(bundle/'model.safetensors'));state=model.state_dict()
        if set(saved)!=set(state) or any(not torch.equal(saved[k],state[k].cpu()) for k in state):raise ValueError('Bundle/checkpoint mismatch')
        if sha256(bundle/'vocab.txt')!=sha256(base/'vocab.txt'):raise ValueError('Bundle vocabulary mismatch')
    else:
        if pending.exists() or pending.is_symlink():preserve_interrupted(pending,bundle)
        h.save(pending,model,base,meta);rename_no_replace(pending,bundle)
    return bundle


def fit(a):
    h.ensure_fit_allowed(a.out);inventory(a.out,'fit')
    cfg,coh,roots,internal,dev,data,rootdata,valid,targets,anchor,tok,f,plock=verify_protocol(a)
    lh=sha256(a.out/'protocol.json');folder=a.out/'arms'
    for rec in f['arms']:
        arm,seed=rec['arm'],rec['seed'];name=f'{arm}-{seed}';steps=prior.old.plan(seed,len(coh[arm]),len(roots),cfg);ph=plock['batch_plan_sha256'][str(seed)]
        if digest(steps)!=ph or len(steps)!=24:raise ValueError('Prior plan changed')
        d=folder/name;d.mkdir(parents=True,exist_ok=True);done=d/'done.json';cp=d/'checkpoints'
        if done.exists():prior.validate_done(d,arm,seed,lh,ph,len(steps));print('skip completed',name,flush=True);continue
        seed_all(seed);model,_,meta=load_bundle(a.base);reference=parameter_reference(model);model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
        start=0;spent=0.;sums=[0.,0.,0.,0.];trace=[];grad_norms=[];state,_=h.load_latest_checkpoint(cp,arm,seed,lh,ph,len(steps))
        if state is not None:
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.random.set_rng_state(state['rng']);start=state['next_batch'];spent=state['seconds'];sums=state['sums'];trace=state['rng_trace'];grad_norms=state['grad_norms']
            if len(grad_norms)!=start or any(not math.isfinite(x) for x in grad_norms):raise ValueError('Invalid resumed gradient diagnostics')
            print('resume',name,start,flush=True)
        t0=time.monotonic()
        for j,step in enumerate(steps):
            if j<start:continue
            pi,ri=step['phrases'],step['roots'];items=[data[arm][k] for k in pi]+[rootdata[k] for k in ri];n=len(pi)
            x,mask,y=tensor_batch(items,list(range(len(items))));trace.append(hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest())
            opt.zero_grad(set_to_none=True);z=model(x,mask);pz,rz=z[:n],z[n:];py,ry=y[:n],y[n:]
            hard=F.cross_entropy(rz,ry,label_smoothing=cfg['label_smoothing']);kl=distill_loss(rz,anchor[ri],cfg);root=(1-cfg['anchor_weight'])*hard+cfg['anchor_weight']*kl
            gold,teacher=prior.old.target_losses(pz,py,targets[arm][pi],cfg);reg=starting_point_penalty(model,reference)
            loss=root+cfg['phrase_weight']*(1.0*gold+0.0*teacher)+reg
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'])
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
            grad_norms.append(float(norm.detach()));opt.step()
            for k,v in enumerate((root,gold,teacher,reg)):sums[k]+=float(v.detach())
            if (j+1)%cfg['checkpoint_every']==0 or j+1==len(steps):
                write_checkpoint(cp,dict(arm=arm,seed=seed,lock_sha256=lh,plan_sha256=ph,total_updates=len(steps),next_batch=j+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),rng_trace=trace,grad_norms=grad_norms,seconds=spent+time.monotonic()-t0,sums=sums))
                print(name,'batch',j+1,'/',len(steps),flush=True)
        final_reg=float(starting_point_penalty(model,reference).detach())
        meta=dict(meta,research=dict(stage='starting-point parameter regularization',arm=arm,seed=seed,alpha=ALPHA,
          reference_sha256=prior.tree.BASE_HASHES['model.safetensors'],lineage='random-initialized student lineage; inherited pretrained SST2 DistilBERT teacher supervision and WordPiece'))
        install_bundle(d,model,a.base,meta,start,len(steps));state,ch=h.load_latest_checkpoint(cp,arm,seed,lh,ph,len(steps))
        if state is None or state['next_batch']!=len(steps):raise ValueError('Missing final checkpoint')
        safe_put_json(done,dict(arm=arm,seed=seed,lock_sha256=lh,plan_sha256=ph,updates=len(steps),checkpoint_sha256=ch,rng_trace=trace,
          post_update_rng_sha256=prior.rng_hash(state['rng']),loss_components=[x/len(steps) for x in sums],final_penalty=final_reg,
          final_reference_l2=(2*final_reg/ALPHA)**.5,gradient_norm_mean=sum(grad_norms)/len(grad_norms),gradient_norm_max=max(grad_norms),
          gradient_clipped_steps=sum(x>cfg['gradient_clip'] for x in grad_norms),
          seconds=spent+time.monotonic()-t0,peak_process_rss_mib=rss_mb(),bundle_sha256=hashes(d/'bundle')))
        print('complete',name,'final_penalty',final_reg,flush=True)


def freeze(a):
    if (a.out/'freeze.json').exists() or (a.out/'dev-opened.json').exists():raise ValueError('Already frozen or scored')
    inventory(a.out,'freeze');*_,f,plock=verify_protocol(a);lh=sha256(a.out/'protocol.json')
    if {p.name for p in (a.out/'arms').iterdir()}!=set(NAMES):raise ValueError('Wrong treatment arm inventory')
    records=[]
    for ctrl in f['arms']:
        name=f"{ctrl['arm']}-{ctrl['seed']}";rec=prior.validate_done(a.out/'arms'/name,ctrl['arm'],ctrl['seed'],lh,plock['batch_plan_sha256'][str(ctrl['seed'])],24)
        if rec['rng_trace']!=ctrl['rng_trace'] or rec['post_update_rng_sha256']!=ctrl['post_update_rng_sha256']:raise ValueError('Treatment/control RNG mismatch')
        records.append(rec)
    safe_put_json(a.out/'freeze.json',dict(protocol_sha256=lh,arms=records,prior_freeze=FREEZE,independent_evaluation_nominee='unchanged seed201',
       primary='mean treatment-minus-control binary accuracy across four continuations',original_test_opened=False,post_prior_dev=True))
    print('freeze',sha256(a.out/'freeze.json'),flush=True)


def controls(rows,dh):
    gold=np.array([r.label for r in rows]);out={}
    for name in NAMES:
        p=OLD/'dev'/name/'prediction.json';v=get_json(p)
        if ((OLD/'dev'/name/'sha256.txt').read_text().strip()!=sha256(p) or v['name']!=name or v['dev_rows_sha256']!=dh
            or v['model_sha256']!=sha256(OLD/'arms'/name/'bundle/model.safetensors') or v['n']!=len(rows)
            or len(v['predictions'])!=len(rows) or set(v['predictions'])-{0,1}):raise ValueError('Control prediction mismatch')
        n=validate_prediction_metrics(v,gold)
        if v['correct']!=n:raise ValueError('Control metric mismatch')
        out[name]=v
    return out


def validate_prediction_metrics(v,gold):
    if len(gold)==0 or v.get('n')!=len(gold) or len(v.get('predictions',[]))!=len(gold) or set(v['predictions'])-{0,1}:raise ValueError('Prediction cache shape mismatch')
    actual=int((np.array(v['predictions'])==gold).sum())
    acc=v.get('accuracy');ce=v.get('cross_entropy')
    if (v.get('correct')!=actual or type(acc) not in (int,float) or not math.isfinite(acc) or abs(acc-actual/len(gold))>1e-6
        or type(ce) not in (int,float) or not math.isfinite(ce) or ce<0):raise ValueError('Prediction cache metric mismatch')
    return actual


def treatment_prediction(a,rec,samples,dh):
    name=f"{rec['arm']}-{rec['seed']}";bundle=a.out/'arms'/name/'bundle';root=a.out/'dev';root.mkdir(exist_ok=True)
    final=root/name;pending=root/(name+'.pending');gold=np.array([y for _,y in samples]);model_hash=sha256(bundle/'model.safetensors')
    def read_bound(folder):
        p=folder/'prediction.json';side=folder/'sha256.txt'
        if not p.is_file() or not side.is_file() or side.read_text().strip()!=sha256(p):raise ValueError('Incomplete prediction cache')
        v=get_json(p)
        if v.get('name')!=name or v.get('model_sha256')!=model_hash or v.get('dev_rows_sha256')!=dh:raise ValueError('Prediction cache identity mismatch')
        validate_prediction_metrics(v,gold)
        return v
    if final.exists():return read_bound(final)
    if pending.exists():
        try:v=read_bound(pending)
        except (ValueError,KeyError,TypeError,OSError):
            preserve_interrupted(pending,final)
        else:
            rename_no_replace(pending,final);return v
    pending.mkdir();model,_,_=load_bundle(bundle);logits=h.predict(model,samples)
    if logits.shape!=(len(samples),2) or not torch.isfinite(logits).all():raise ValueError('Invalid treatment logits')
    predictions=logits.argmax(1).tolist();labels=torch.tensor([y for _,y in samples]);correct=int((torch.tensor(predictions)==labels).sum())
    v=dict(name=name,predictions=predictions,n=len(samples),correct=correct,accuracy=correct/len(samples),
           cross_entropy=float(F.cross_entropy(logits,labels)),model_sha256=model_hash,dev_rows_sha256=dh)
    safe_put_json(pending/'prediction.json',v);(pending/'sha256.txt').write_text(sha256(pending/'prediction.json')+'\n')
    read_bound(pending);rename_no_replace(pending,final);return v


def dev(a):
    if not (a.out/'freeze.json').exists():raise ValueError('Freeze required before dev scoring')
    inventory(a.out,'dev');cfg,coh,roots,internal,rows,data,rootdata,valid,targets,anchor,tok,oldf,plock=verify_protocol(a);f=get_json(a.out/'freeze.json');fh=sha256(a.out/'freeze.json');lh=sha256(a.out/'protocol.json')
    if f['protocol_sha256']!=lh or len(f['arms'])!=len(NAMES) or {f"{x['arm']}-{x['seed']}" for x in f['arms']}!=set(NAMES):raise ValueError('Freeze mismatch')
    for rec in f['arms']:
        d=a.out/'arms'/f"{rec['arm']}-{rec['seed']}"
        if prior.validate_done(d,rec['arm'],rec['seed'],lh,plock['batch_plan_sha256'][str(rec['seed'])],24)!=rec:raise ValueError('Frozen treatment changed')
    dh=h.row_digest(rows);ctrl=controls(rows,dh)
    marker=dict(freeze_sha256=fh,dev_rows_sha256=dh,split='original repeatedly reused SST dev',original_test_opened=False)
    mp=a.out/'dev-opened.json'
    if mp.exists():
        if get_json(mp)!=marker:raise ValueError('Dev marker changed')
    else:safe_put_json(mp,marker)
    samples=list(zip(teacher_tokens(tok,rows,64),[r.label for r in rows]));gold=np.array([r.label for r in rows]);results={};pairs=[];diffs=[]
    for rec in f['arms']:
        name=f"{rec['arm']}-{rec['seed']}";v=treatment_prediction(a,rec,samples,dh);c=ctrl[name]
        validate_prediction_metrics(v,gold)
        x=np.array(v['predictions'])==gold;y=np.array(c['predictions'])==gold;d=x.astype(float)-y.astype(float);diffs.append(d)
        pairs.append(dict(name=name,treatment_minus_control=float(d.mean()),corrected=int((d>0).sum()),newly_wrong=int((d<0).sum())))
        results[name]={k:v2 for k,v2 in v.items() if k!='predictions'};results[name]['control_correct']=c['correct'];results[name]['control_accuracy']=c['accuracy']
    groups={v:i for i,v in enumerate(sorted(set(key(r.text) for r in rows)))};gid=np.array([groups[key(r.text)] for r in rows]);ng=len(groups)
    mean=np.mean(np.stack(diffs),axis=0);sums=np.bincount(gid,weights=mean,minlength=ng);counts=np.bincount(gid,minlength=ng);rng=np.random.default_rng(cfg['bootstrap_seed']);boot=[]
    for _ in range(cfg['bootstrap_replicates']):
        ix=rng.integers(0,ng,size=ng);boot.append(sums[ix].sum()/counts[ix].sum())
    report=dict(freeze_sha256=fh,split=marker['split'],primary='binary accuracy',results=results,paired=pairs,
      primary_mean_treatment_minus_control=float(mean.mean()),paired_group_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
      caveat='Adaptive reused dev; four correlated continuations share one starting model; different graph/compute; not independent validation.',original_test_opened=False)
    p=a.out/'report.json'
    if p.exists():
        if get_json(p)!=report:raise ValueError('Existing report differs')
    else:safe_put_json(p,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['protocol','fit','freeze','dev'])
    for n in ('data','base','tree-a','tree-b','out','prior','teacher','config'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();cpu(1);output_guard(a)
    with h.writer(a.out):{'protocol':protocol,'fit':fit,'freeze':freeze,'dev':dev}[a.stage](a)
if __name__=='__main__':main()
