"""Fit each condition once with verified recovery, then require joint all-arm freeze."""
from pathlib import Path
from zipfile import ZipFile
import math,os,time,contextlib,argparse,shutil
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from frozen_cache import check,sha256,digest,read,save_new,encoded
import frozen_cache as fc
import evaluate_frozen as ev
import interaction as I
from clause_data import pin
from cpu_sentiment.util import rss_mb
from engine import tensor_hash,module_hash

HERE=Path(__file__).resolve().parent
SOURCES=('DESIGN.md','interaction.py','fit_interaction.py','score_interaction.py','test_interaction.py','screen-report.json','screen-audit.json')
PRIOR_REPORT='6850f66248e53ead27c069faef0510b8f5cf836fe0cfc9efb1f6a54af65373bc'
PRIOR_CACHE='d690e74f6b7a2f4424513fc49320ba80ab95e15695e58931cb626cb6673083a8'
TOKEN='37f0ba260ddf9de6945fa76fa6c4bf1298a2783ce1d751c0ae670985f36ad4a8'
CAP=360.;WINDOW=105.

def prepare(a):
    check(sha256(Path(I.en.__file__))=='5f7eab6dbcb1f7c7991854ce3d40b347d740e40971e5e9845b4e314a0392f2bc' and sha256(Path(ev.pa.__file__))=='235e3a5b18e566224aceb3143e5d1f919998c0ac0363a1a8900a430a7e340340','online dependencies')
    check(sha256(Path(ev.__file__))=='04eb318d0c8535d643280fe0f773fd07ba31dcf6c1ccf3cbf775b56cec7ccb9a','evaluator')
    check(sha256(HERE/'screen-audit.json')==I.AUDIT and sha256(HERE/'screen-report.json')==read(HERE/'screen-audit.json')['report'],'screen evidence')
    check(sha256(a.parent/'report.json')==PRIOR_REPORT and sha256(a.parent/'dev'/I.cr.MODEL/'prediction.json')==PRIOR_CACHE,'parent evidence')
    gold,train,hold,t,screen=I.prepare(a);arch=screen['arch'];asset=screen['student_assets']['model.safetensors'];f=a.parent/'arms'/I.cr.MODEL/'bundle/model.safetensors';src=load_file(str(pin(f,asset)))
    plans={str(s):I.schedule(gold,train,s) for s in I.SEEDS};check(len({digest(p) for p in plans.values()})==2,'plan collision')
    spec=dict(name='clause-interaction-transfer-v1',screen=I.SCREEN,screen_receipt=I.GATE,screen_audit=I.AUDIT,source={n:sha256(HERE/n) for n in SOURCES},
      parent_freeze=I.cr.PARENT,parent_model=asset,parent_report=PRIOR_REPORT,parent_prediction=PRIOR_CACHE,anchor=I.cr.MODEL,origin=module_hash(src),frozen_embedding=tensor_hash(src['tokens.weight']),arch=arch,
      engine=sha256(Path(I.en.__file__)),metric_helper=sha256(Path(ev.pa.__file__)),evaluator=sha256(Path(ev.__file__)),runtime=fc.runtime(),root_order=digest(gold),n_roots=len(gold),training_pairs=len(train),reserved_pairs=len(hold),
      train_digest=screen['roster']['training_digest'],reserved_digest=screen['roster']['reserved_digest'],target_digest=tensor_hash(t),schedules={s:digest(v) for s,v in plans.items()},
      order=list(I.NAMES),seeds=list(I.SEEDS),epochs=I.EPOCHS,steps=I.TOTAL,checkpoints=list(range(I.STEPS,I.TOTAL+1,I.STEPS)),lr=I.LR,decay=I.WD,ce_weight=I.CE,synthetic_weight=I.LEVEL,smoothing=I.SMOOTH,
      budget_s=CAP,reservation_s=WINDOW,rows=ev.ROWS,ordered_inputs=TOKEN,primary='true_minus_null',contrasts=['true_minus_null','true_minus_parent','null_minus_parent'],rng=20270103,draws=20000,
      original_test_opened=False,nominee='unchanged seed201',scope='Repeatedly reused development; two shuffles, one trained parent. Synthetic scores describe behavior, not accuracy.')
    return spec,(gold,train,hold,t,src,plans)


def package(a,spec):
    check(a.pin and a.archive and a.archive_sha,'package required');f=pin(a.out/'protocol.json',a.pin);check(f.read_bytes()==encoded(spec),'protocol drift')
    with ZipFile(pin(a.archive,a.archive_sha)) as z:
        check(len(set(z.namelist()))==len(z.namelist()) and z.read('protocol.json')==encoded(spec),'package lock')
        for n in SOURCES:check(z.read('clause-transfer/'+n)==(HERE/n).read_bytes(),'source package')


def clock(folder,binding):
    if not folder.exists():return 0.,0
    keys={p.name for p in folder.iterdir() if not p.name.startswith('.pending-')};n=sum(k.endswith('.open') for k in keys);total=0.
    for k in range(n):
        op=folder/f'{k:04d}.open';cl=op.with_suffix('.closed');check(op.name in keys,'clock gap');keys.remove(op.name);row=read(op)
        check(row==dict(prior=total,binding=binding,max_s=min(CAP-total,WINDOW)) and row['max_s']>3,'bad carry')
        if cl.name in keys:
            keys.remove(cl.name);receipt=read(cl);dt=receipt['elapsed'];check(receipt['opening']==sha256(op) and 0<=dt<=row['max_s'],'bad close')
        else:dt=row['max_s']
        total+=dt
    check(not keys and total<=CAP,'clock inventory');return total,n

@contextlib.contextmanager
def reserve(folder,binding):
    folder.mkdir(exist_ok=True);used,n=clock(folder,binding);amount=min(CAP-used,WINDOW);check(amount>3.,'cap exhausted');op=folder/f'{n:04d}.open';start=time.monotonic()
    save_new(op,encoded(dict(prior=used,binding=binding,max_s=amount)))
    try:yield start+amount
    finally:
        dt=time.monotonic()-start;save_new(op.with_suffix('.closed'),encoded(dict(opening=sha256(op),elapsed=dt)));check(dt<=amount,'over budget')


def history(d,bind):
    paths=sorted(d.glob('step-*'));wanted=list(range(I.STEPS,I.TOTAL+1,I.STEPS))
    check([p.name for p in paths]==[f'step-{j:04d}' for j in wanted[:len(paths)]],'noncontiguous checkpoints')
    rows=[];prev=None
    for path,j in zip(paths,wanted):
        rec=path/'record.json';r=read(rec);check(r['previous']==prev and r['binding']==bind and r['step']==j and sha256(path/'state.pt')==r['payload'],'chain')
        check(set(p.name for p in path.iterdir())=={'record.json','state.pt'},'unknown file');prev=sha256(rec);rows.append(r)
    return rows,prev


def state_check(m,opt,d,name,binding,rows):
    if not rows:return [],[]
    j=rows[-1]['step'];z=torch.load(d/f'step-{j:04d}'/'state.pt',map_location='cpu',weights_only=True)
    trace,stats=I.restore(m,opt,z,name,binding,j)
    for r in rows:
        check(digest(trace[:r['step']])==r['trace'] and digest(stats[:r['step']])==r['diagnostics'],'state history')
    check(tensor_hash(torch.get_rng_state())==rows[-1]['rng'] and module_hash(m.state_dict())==rows[-1]['student'],'terminal state');return trace,stats


def commit(m,opt,d,name,bind,prev,trace,stats,t0,c0):
    j=len(trace);z=I.freeze_state(m,opt,name,bind,j,trace,stats);I.en.validate_optimizer(z['optimizer'],opt,j,I.rate(j-1))
    tmp=d/f'.pending-{time.time_ns()}';tmp.mkdir();p=tmp/'state.pt';dest=d/f'step-{j:04d}';check(not dest.exists(),'repeated state')
    with p.open('xb') as f:torch.save(z,f);f.flush();os.fsync(f.fileno())
    check(all(torch.isfinite(t).all() for t in m.state_dict().values()),'nonfinite model')
    row=dict(binding=bind,previous=prev,step=j,payload=sha256(p),rng=tensor_hash(z['rng']),student=module_hash(m.state_dict()),trace=digest(trace),diagnostics=digest(stats),
     root_ce=float(np.mean([v[0] for v in stats[-I.STEPS:]])),synthetic_mse=float(np.mean([v[1] for v in stats[-I.STEPS:]])),clipped=sum(t[2]>1 for t in stats[-I.STEPS:]),
     peak_mib=rss_mb(),seconds=time.monotonic()-t0,process_cpu_s=time.process_time()-c0)
    save_new(tmp/'record.json',encoded(row));tmp.rename(dest);fc.fsync_dir(d);return sha256(dest/'record.json')


def binding(a,name,sp):return digest(dict(protocol=a.pin,name=name,plan=sp['schedules'][name[:3]],parent=sp['parent_model']))

def fit(d,name,bind,sp,ctx,ref=None):
    gold,train,_,teacher,src,plans=ctx;seed=int(name[:3]);arm=name[4:];steps=plans[str(seed)]
    check(not (d/'done.json').exists(),'completed fit');d.mkdir(exist_ok=True);c=d/'clock'
    with reserve(c,bind):
        m,opt=I.make(sp['arch'],src);check(module_hash(m.state_dict())==sp['origin'] and digest(steps)==sp['schedules'][str(seed)],'plan or origin')
        rows,prev=history(d,bind);trace,stats=state_check(m,opt,d,name,bind,rows)
        check(not (d/'endpoint.safetensors').exists() or len(trace)==I.TOTAL,'early endpoint')
        if ref is not None:check(trace==ref[:len(trace)],'prefix')
    for end in sp['checkpoints'][len(rows):]:
        with reserve(c,bind) as stop:
            t0=time.monotonic();c0=time.process_time()
            while len(trace)<end:
                j=len(trace);check(time.monotonic()+3<stop,'time cap');t,row=I.update(m,opt,arm,seed,j,gold,train,teacher,steps[j]);trace.append(t);stats.append(row)
                if ref is not None:check(t==ref[j],'paired trace drift')
            prev=commit(m,opt,d,name,bind,prev,trace,stats,t0,c0)
        print('committed',name,end,'charged_s',round(clock(c,bind)[0],3),flush=True)
    with reserve(c,bind):
        check(len(trace)==I.TOTAL and tensor_hash(m.tokens.weight)==sp['frozen_embedding'],'task or frozen table')
        out=d/'endpoint.safetensors'
        if not out.exists():
            tmp=d/f'.pending-inference-{time.time_ns()}';save_file(m.state_dict(),str(tmp))
            with tmp.open('rb') as f:os.fsync(f.fileno())
            os.link(tmp,out);tmp.unlink();fc.fsync_dir(d)
        check(module_hash(load_file(str(out)))==module_hash(m.state_dict()),'saved model');endpoint=sha256(out)
    done=dict(name=name,binding=bind,history=prev,steps=len(trace),endpoint=endpoint,trace=digest(trace),rng=tensor_hash(torch.get_rng_state()),charged_s=clock(c,bind)[0])
    save_new(d/'done.json',encoded(done));print('complete',name,sha256(d/'done.json'),round(done['charged_s'],3),flush=True)


def verify(d,name,bind,sp,ctx):
    check((d/'done.json').is_file(),'incomplete');z=read(d/'done.json');rows,prev=history(d,bind);m,o=I.make(sp['arch'],ctx[4]);trace,stats=state_check(m,o,d,name,bind,rows);f=d/'endpoint.safetensors'
    check(len(trace)==I.TOTAL and tensor_hash(m.tokens.weight)==sp['frozen_embedding'] and module_hash(load_file(str(f)))==module_hash(m.state_dict()),'endpoint mismatch')
    check(z==dict(name=name,binding=bind,history=prev,steps=I.TOTAL,endpoint=sha256(f),trace=digest(trace),rng=tensor_hash(torch.get_rng_state()),charged_s=clock(d/'clock',bind)[0]),'terminal receipt')
    return z,trace


def queue(a,sp,ctx):
    root=a.out/'arms';root.mkdir(exist_ok=True);check({v.name for v in root.iterdir()}<=set(I.NAMES),'inventory');done={};refs={}
    for i,name in enumerate(I.NAMES):
        d=root/name;bind=binding(a,name,sp);seed=name[:3]
        if not (d/'done.json').exists():
            check(a.stage=='fit' and not any((root/k).exists() for k in I.NAMES[i+1:]),'missing or reordered arm')
            free=shutil.disk_usage(a.out).free;need=1200000000+(4-i)*145000000;check(free>=need,'low storage');fit(d,name,bind,sp,ctx,refs.get(seed))
        z,trace=verify(d,name,bind,sp,ctx);check(refs.setdefault(seed,trace)==trace,'different RNG');done[name]=z
    check(len({v['endpoint'] for v in done.values()})==4,'duplicate models');return dict(protocol=a.pin,arms=done,original_test_opened=False,nominee='unchanged seed201')


def parser():
    p=argparse.ArgumentParser()
    for k in ('parent','cache','teacher','sst','screen','out','archive'):p.add_argument('--'+k,type=Path,required=k!='archive')
    for k in ('pin','archive-sha'):p.add_argument('--'+k)
    return p

def location(a):
    path=a.out.resolve();check(path==a.out.absolute(),'output alias')
    for p in (a.parent,a.screen,a.teacher,a.cache,a.sst,HERE):
        f=p.resolve();check(f!=path and f not in path.parents and path not in f.parents,'overlapping output')

def execute(a):
    location(a)
    if a.stage=='lock':check(not a.out.exists(),'existing lock')
    else:check((a.out/'protocol.json').is_file(),'no protocol')
    with fc.writer(a.out):
        check(not (a.out/'freeze.json').exists() and not (a.out/'dev').exists(),'frozen or scored');spec,ctx=prepare(a)
        if a.stage=='lock':save_new(a.out/'protocol.json',encoded(spec));print('protocol',sha256(a.out/'protocol.json'));return
        package(a,spec);check(a.stage in ('fit','freeze'),'stage')
        if a.stage=='fit':check(not all((a.out/'arms'/n/'done.json').is_file() for n in I.NAMES),'all complete')
        fr=queue(a,spec,ctx)
        if a.stage=='freeze':save_new(a.out/'freeze.json',encoded(fr));print('frozen',sha256(a.out/'freeze.json'))

if __name__=='__main__':
    p=parser();p.add_argument('stage',choices=('lock','fit','freeze'));opt=p.parse_args();fc.cpu(2);execute(opt)
