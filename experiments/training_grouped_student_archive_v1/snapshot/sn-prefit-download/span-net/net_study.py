"""Matched, train-only, paired study. Does not invoke a trained model on omitted roots."""
import argparse,math,os,contextlib,shutil,time
from pathlib import Path
from zipfile import ZipFile
import torch,numpy as np
import net_core as c
import engine
import frozen_cache as fc
from frozen_cache import check,encoded,read,sha256,digest,save_new
from cpu_sentiment.util import rss_mb

HERE=Path(__file__).resolve().parent
CODE=('net_core.py','net_study.py','net_eval.py','test_net.py','pilot.py','timing.json','DESIGN.md')
CAP=180.;WINDOW=90.;MAX_BYTES=13_500_000;RESERVE=1_000_000_000
TIMING='08ed40f98e2d814a1cc16accb3ce70653fd3dee2ee9f593b55d1db51415fe722'
EVAL_SEED=20270105

def prepare(a):
    import cpu_sentiment.repr_model as rm
    root=Path(rm.__file__).parent;lock=read(c.prior.pin(a.cache/'lock.json',c.CACHE_LOCK));check({x.name:sha256(x) for x in root.glob('*.py')}==lock['sources']['pr27_source'],'original source')
    check(sha256(Path(fc.__file__))==lock['sources']['frozen_cache.py'] and sha256(Path(engine.__file__))=='5f7eab6dbcb1f7c7991854ce3d40b347d740e40971e5e9845b4e314a0392f2bc','auxiliary deps')
    probe=read(c.prior.pin(HERE/'timing.json',TIMING));check(probe['arm_projection_s']*1.5+12<=CAP and probe['arm_projection_s']*.75+10<=WINDOW and probe['peak_mib']<1200 and probe['checkpoint_bytes']<=MAX_BYTES,'pilot criteria')
    parts,x,y=c.roster(a.cache);check(probe['folds']==[z['proof'] for z in parts],'prior rosters');start={};plans={};steps=0
    for s in c.SEEDS:
        model,opt=c.construct(s);start[str(s)]=c.weights(model.state_dict());check(sum(v.numel() for v in model.parameters())==probe['parameters']==1062786,'model');del model,opt
        for k,p in enumerate(parts):
            epochs=[c.batches(p['lengths'],k,s,j) for j in range(c.EPOCHS)];n=len(epochs[0]);check(all(len(z)==n for z in epochs),'pass lengths')
            plans[f'{k}-{s}']=dict(epoch_digests=[digest(z) for z in epochs],per_epoch=n,steps=c.EPOCHS*n,checkpoints=[2*n,4*n]);steps+=2*n*c.EPOCHS
    check(len(set(start.values()))==2 and steps==23776,'starts or steps')
    check(math.isclose(probe['mean_step_s']*steps,probe['all_projection_s'],rel_tol=1e-12),'total seconds')
    spec=dict(name='training-span-transformer-v1',base='8300039993b851443c2954937e7c1fd6b98653f7',source={n:sha256(HERE/n) for n in CODE},prior=c.AUDIT,prior_source=c.SOURCE,root_reference=c.prior.PRIOR,manifest=c.prior.MANIFEST,
        cache_lock=c.CACHE_LOCK,execution_helpers={k:sha256(Path(m.__file__)) for k,m in [('engine',engine),('frozen_cache',fc)]},runtime=fc.runtime(),arch=c.ARCH,parameters=probe['parameters'],initial=start,
        folds=[v['proof'] for v in parts],policies=list(c.POLICIES),seeds=list(c.SEEDS),epochs=c.EPOCHS,batch=c.BATCH,peak_lr=c.RATE,weight_decay=c.DECAY,label_smoothing=c.SMOOTH,order=list(c.NAMES),plans=plans,
        updates=steps,arm_cap_s=CAP,reservation_s=WINDOW,checkpoint_cap=MAX_BYTES,spare_bytes=RESERVE,primary='placebo_minus_matched_block',unit='original training root',rows=6047,draws=20000,rng=EVAL_SEED,
        no_teacher=True,original_test_opened=False,original_dev_opened=False,nominee='unchanged seed201',scope='Internal five-fold training diagnostic only. Token IDs from pretrained vocabulary; no inherited weights or teacher targets.')
    return spec,(parts,x,y)

def package(a,sp):
    check(a.pin and a.package and a.package_sha,'publication pins required');check(c.prior.pin(a.out/'protocol.json',a.pin).read_bytes()==encoded(sp),'lock mismatch')
    with ZipFile(c.prior.pin(a.package,a.package_sha)) as z:
        check(len(z.namelist())==len(set(z.namelist())) and z.read('protocol.json')==encoded(sp),'protocol in archive')
        for k in CODE:check(z.read('span-net/'+k)==(HERE/k).read_bytes(),'training source changed')

def clock(d,bind):
    if not d.exists():return 0.,0
    files={f.name for f in d.iterdir() if not f.name.startswith('.pending-')};n=sum(k.endswith('.open') for k in files);used=0.
    for j in range(n):
        op=d/f'{j:04d}.open';cl=op.with_suffix('.closed');check(op.name in files,'clock gap');files.remove(op.name);m=read(op)
        check(m==dict(binding=bind,prior=used,maximum=min(WINDOW,CAP-used)) and m['maximum']>3,'clock carry')
        if cl.name in files:
            files.remove(cl.name);q=read(cl);dt=q['elapsed'];check(q['opening']==sha256(op) and 0<=dt<=m['maximum'],'overdue close')
        else:dt=m['maximum']
        used+=dt
    check(not files and used<=CAP,'time budget');return used,n

@contextlib.contextmanager
def reserve(d,bind):
    d.mkdir(exist_ok=True);used,j=clock(d,bind);budget=min(WINDOW,CAP-used);check(budget>3.,'cap exhausted');f=d/f'{j:04d}.open';t=time.monotonic();save_new(f,encoded(dict(binding=bind,prior=used,maximum=budget)))
    try:yield t+budget
    finally:
        elapsed=time.monotonic()-t;save_new(f.with_suffix('.closed'),encoded(dict(opening=sha256(f),elapsed=elapsed)));check(elapsed<=budget,'over budget')

def binding(pin,name,sp):
    k,s,v=c.split(name);return digest(dict(protocol=pin,arm=name,fit=sp['folds'][k]['methods'][v]['fit_hash'],plan=sp['plans'][f'{k}-{s}']['epoch_digests']))

def records(d,bind,plan):
    prev=None;rows=[];dirs=sorted(d.glob('step-*'))
    check([p.name for p in dirs]==[f'step-{n:04d}' for n in plan['checkpoints'][:len(dirs)]],'state inventory')
    for p,n in zip(dirs,plan['checkpoints']):
        check({k.name for k in p.iterdir()}=={'state.pt','record.json'},'snapshot files');r=read(p/'record.json');payload=p/'state.pt'
        check(r['step']==n and r['binding']==bind and r['previous']==prev and r['bytes']==payload.stat().st_size<=MAX_BYTES and c.prior.h(payload)==r['payload'],'chain or payload')
        rows.append(r);prev=sha256(p/'record.json')
    return rows,prev

def restore(d,bind,m,opt,plan,rows):
    if not rows:return [],[]
    n=rows[-1]['step'];z=torch.load(d/f'step-{n:04d}'/'state.pt',weights_only=True,map_location='cpu',mmap=True)
    check(set(z)=={'step','binding','model','opt','rng','trace','stats'} and z['binding']==bind and z['step']==len(z['trace'])==len(z['stats'])==n,'payload identity')
    engine.verify_state_dict(z['model'],m.state_dict());engine.validate_optimizer(z['opt'],opt,n,c.rate(n-1,plan['steps']))
    check(c.weights(z['model'])==rows[-1]['model'] and c.tensorhash(z['rng'])==rows[-1]['rng'],'terminal identity')
    check(all(len(v)==3 and all(math.isfinite(t) and t>=0 for t in v) and v[2]==c.rate(j,plan['steps']) for j,v in enumerate(z['stats'])),'time series')
    for r in rows:
        j=r['step'];check(digest(z['trace'][:j])==r['trace'] and digest(z['stats'][:j])==r['stats'],'prefix')
    m.load_state_dict(z['model'],strict=True);opt.load_state_dict(z['opt']);torch.set_rng_state(z['rng']);return z['trace'],z['stats']

def write(d,bind,prev,m,opt,trace,stats,plan,t,proc):
    j=len(trace);check(j==len(stats) and j in plan['checkpoints'],'checkpoint step');engine.validate_optimizer(opt.state_dict(),opt,j,c.rate(j-1,plan['steps']))
    check(all(torch.isfinite(v).all() for v in m.state_dict().values()),'nonfinite model')
    tmp=d/f'.pending-{time.time_ns()}';dest=d/f'step-{j:04d}';check(not dest.exists(),'existing state');tmp.mkdir();file=tmp/'state.pt'
    state=dict(step=j,binding=bind,model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,stats=stats)
    with file.open('xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    size=file.stat().st_size;check(size<=MAX_BYTES,'checkpoint too large');part=stats[-2*plan['per_epoch']:]
    row=dict(step=j,binding=bind,previous=prev,bytes=size,payload=c.prior.h(file),model=c.weights(state['model']),trace=digest(trace),stats=digest(stats),rng=c.tensorhash(state['rng']),mean_ce=float(np.mean([x[0] for x in part])),clipped=sum(x[1]>1 for x in part),
             seconds=time.monotonic()-t,cpu_s=time.process_time()-proc,peak_mib=rss_mb())
    save_new(tmp/'record.json',encoded(row));tmp.rename(dest);fc.fsync_dir(d);return sha256(dest/'record.json')

def fit(d,bind,name,sp,parts,source,ref,limit=2):
    check(not (d/'done.json').exists() and limit in (1,2),'finished or segment count');k,s,v=c.split(name);folder=d/'clock';d.mkdir(exist_ok=True);plan=sp['plans'][f'{k}-{s}'];fold=parts[k];ix=fold['pair'][v];y=fold['labels']
    with reserve(folder,bind):
        m,opt=c.construct(s);check(c.weights(m.state_dict())==sp['initial'][str(s)],'random start');m.train()
        check(c.arrayhash(ix)==sp['folds'][k]['methods'][v]['ordered_hash'] and c.arrayhash(y)==sp['folds'][k]['labels_digest'] and set(ix).isdisjoint(fold['query']),'fit data')
        rows,prev=records(d,bind,plan);trace,stats=restore(d,bind,m,opt,plan,rows)
        if ref is not None:check(trace==ref[:len(trace)],'resumed trace')
    for stop in plan['checkpoints'][len(rows):len(rows)+limit]:
        with reserve(folder,bind) as deadline:
            t=time.monotonic();proc=time.process_time()
            for e in range(len(trace)//plan['per_epoch'],stop//plan['per_epoch']):
                batches=c.batches(fold['lengths'],k,s,e);check(digest(batches)==plan['epoch_digests'][e],'shuffle');c.epoch_seed(k,s,e)
                for batch in batches:
                    j=len(trace);check(time.monotonic()+3<deadline,'segment time');z,row=c.step(m,opt,[source[ix[i]] for i in batch],[y[i] for i in batch],j,plan['steps']);trace.append(z);stats.append(row)
                    if ref is not None:check(ref[j]==z,'paired trace')
            check(len(trace)==stop,'segment');prev=write(d,bind,prev,m,opt,trace,stats,plan,t,proc)
        print('commit',name,stop,'charged',round(clock(folder,bind)[0],4),flush=True)
    if len(trace)==plan['steps']:
        used,_=clock(folder,bind);done=dict(name=name,binding=bind,initial=sp['initial'][str(s)],steps=len(trace),trace=digest(trace),model=c.weights(m.state_dict()),history=prev,charged_s=used)
        save_new(d/'done.json',encoded(done));print('done',name,sha256(d/'done.json'),flush=True)

def verify(d,bind,name,sp):
    k,s,_=c.split(name);p=sp['plans'][f'{k}-{s}'];check((d/'done.json').is_file(),'complete only');rows,prev=records(d,bind,p);check(len(rows)==2,'two checkpoints')
    model,opt=c.construct(s);check(c.weights(model.state_dict())==sp['initial'][str(s)],'start');trace,stats=restore(d,bind,model,opt,p,rows);used,_=clock(d/'clock',bind)
    q=read(d/'done.json');check(q==dict(name=name,binding=bind,initial=sp['initial'][str(s)],steps=p['steps'],trace=digest(trace),model=c.weights(model.state_dict()),history=prev,charged_s=used),'completion')
    return q,trace

def admission(root):
    n=len(list(root.glob('*/step-*/state.pt')));need=MAX_BYTES*(len(c.NAMES)*2-n+16)+RESERVE;free=shutil.disk_usage(root).free;check(free>=need,'storage margin');return free,need

def queue(a,sp,ctx):
    root=a.out/'arms';root.mkdir(exist_ok=True);check({k.name for k in root.iterdir()}<=set(c.NAMES),'arm inventory');done={};refs={};parts,x,_=ctx;built=0
    for i,name in enumerate(c.NAMES):
        k,s,_=c.split(name);d=root/name;bind=binding(a.pin,name,sp)
        if not (d/'done.json').exists():
            check(a.stage=='fit' and not any((root/k).exists() for k in c.NAMES[i+1:]),'arm order or incomplete freeze')
            if built>=a.limit:return None
            free,need=admission(root);print('next',name,'free',free,'required',need,flush=True)
            fit(d,bind,name,sp,parts,x,refs.get((k,s)));built+=1
        item,trace=verify(d,bind,name,sp);check(trace==refs.setdefault((k,s),trace),'unequal inputs or stochastic streams');done[name]=item
    check(len({z['model'] for z in done.values()})==len(c.NAMES),'identical endpoints')
    return dict(protocol=a.pin,arms=done,original_test_opened=False,original_dev_opened=False,nominee='unchanged seed201')

def parser():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--pin');p.add_argument('--package',type=Path);p.add_argument('--package-sha');return p

def location(a):
    out=a.out.resolve();check(out==a.out.absolute(),'path');
    for folder in (a.cache,HERE,c.prior.HERE):
        q=folder.resolve();check(q!=out and q not in out.parents and out not in q.parents,'overlap')

def execute(a):
    location(a)
    if a.stage=='lock':check(not a.out.exists(),'existing lock')
    else:check((a.out/'protocol.json').exists(),'lock required')
    with fc.writer(a.out):
        check(not (a.out/'freeze.json').exists() and not (a.out/'scores').exists(),'already frozen');sp,ctx=prepare(a)
        if a.stage=='lock':save_new(a.out/'protocol.json',encoded(sp));print('protocol',sha256(a.out/'protocol.json'));return
        package(a,sp)
        if a.stage=='fit':check(type(a.limit) is int and 1<=a.limit<=len(c.NAMES) and not all((a.out/'arms'/k/'done.json').exists() for k in c.NAMES),'limit or complete')
        else:check(a.stage=='freeze','stage')
        fr=queue(a,sp,ctx)
        if a.stage=='freeze':save_new(a.out/'freeze.json',encoded(fr));print('freeze',sha256(a.out/'freeze.json'))

if __name__=='__main__':
    p=parser();p.add_argument('stage',choices=('lock','fit','freeze'));p.add_argument('--limit',type=int);a=p.parse_args();fc.cpu(2);execute(a)
