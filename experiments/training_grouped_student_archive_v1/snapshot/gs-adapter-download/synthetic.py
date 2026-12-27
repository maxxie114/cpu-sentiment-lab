"""Isolated end-to-end regression. No real input cache argument or original run folder."""
import random,sys,os,shutil,copy,hashlib,contextlib,time,json
from pathlib import Path
import numpy as np
import guard as g,contracts as c,runtime as r,students as s,execute as run,independent
from guard import check,digest,tag,read,filehash,FOLDS,SEEDS,MODES

TINY=dict(vocab_size=176,width=8,layers=2,heads=2,max_len=16,dropout=.12,lexical=4)

def fixture(rt):
    # Invented symbols, never corpus examples. Three roots share an entire synthetic 4-gram.
    import graph_tools as gt
    rng=random.Random(47251);roots=[];phrases=[];labels=[];shared=(132,133,134,135)
    for n in range(600):
        label=rng.randrange(2);labels.append(label);feature=104+int(label^(rng.random()<.23));w=(feature,*[rng.randrange(107,169) for _ in range(5 if n<300 else 3)])
        if n<3:w=(feature,*shared,150+n)
        if n==300:w=shared
        (roots if n<300 else phrases).append(w)
    rows=roots+phrases;check(len(set(rows))==600,'synthetic uniqueness');arcs,bags=rt.cc.relations(rows);parts=sorted(rt.cc.groups(len(rows),arcs|bags));which=gt.assign(parts,300,600)
    represented=[x for x in parts if min(x)<300];lookup={i:j for j,p in enumerate(represented) for i in p if i<300};groups=[lookup[i] for i in range(300)]
    ctx={};held={}
    for k in FOLDS:
        fit=[i for i,v in enumerate(which) if v!=k];q=[i for i in range(300) if which[i]==k];inner,proof=rt.cc.split([rows[i] for i in fit]);alternate,_=rt.b.independent(parts,fit)
        check(inner.tolist()==alternate,'fixture allocation');ctx[k]=r.block_context(rt,rows,labels,300,fit,q,inner,proof,k);held[k]=(q,[[101,*rows[i],102] for i in q],[labels[i] for i in q])
    r.verify_context(ctx,groups,300);return ctx,groups,held

def tiny(rt):
    other=copy.copy(rt);other.arch=TINY;other.initial={}
    for seed in SEEDS:
        model,opt=rt.core.construct(seed,arch=TINY);other.initial[str(seed)]=rt.core.weights(model.state_dict());del model,opt
    return other

def roundtrip(root,records):
    # In-memory return, via a pipe into exactly the same stream reader as the offline witness command.
    import threading
    for i,(name,rec) in enumerate(records.items()):
        t=rec['terminal'];p=root/'arms'/name/f"step-{t['step']:04d}"/'state.pt';rx,tx=os.pipe()
        def send():
            with os.fdopen(tx,'wb') as dest,p.open('rb') as source:shutil.copyfileobj(source,dest)
        thread=threading.Thread(target=send);thread.start()
        with os.fdopen(rx,'rb') as source:g.receipt(root/'witnesses'/(name+'.json'),root,name,rec,source,digest(['synthetic-only',i]))
        thread.join()

def exercise(a):
    root=a.fixture;g.protect(root,[v for k,v in vars(a).items() if k!='fixture' and isinstance(v,Path)])
    check(root.name.startswith('toy-') and not root.exists() and shutil.disk_usage(root.parent).free>=1030000000,'fresh toy directory and space');t0=time.monotonic()
    full=r.bind_runtime(a);rt=tiny(full);ctx,groups,held=fixture(rt);protocol=dict(type='artificial-only',students=30,roots=300,arch=TINY,initial=digest(rt.initial));binding=dict(purpose='synthetic-only',package=digest(protocol));bound=r.roster(ctx,groups)
    def toy_guard(n=0):
        # Separate small-fixture budget. The production guard has no fixture flag.
        check(0<=n<=30 and shutil.disk_usage(root).free>=1010000000 and g.allocated(root)<16000000,'toy budget')
    with g.writer(root,True):
        key=run.lock_run(root,binding,bound,protocol);run.phase(root,'targets');g.save(root/'target-start.json',dict(run=key,package=binding['package']));seal=r.teacher_panel(rt,root,ctx,key,True,stage=toy_guard)
    with g.writer(root,False):
        run.phase(root,'fit');run.verify_run(root,key,binding,bound,protocol);r.teacher_panel(rt,root,ctx,key,False,seal);part=s.queue(rt,root,ctx,key,seal,5,toy_guard);check(len(part)==5,'clean prefix');prefix=[v['done_hash'] for v in part.values()]
    with g.writer(root,False):
        run.phase(root,'fit');records=s.queue(rt,root,ctx,key,seal,30,toy_guard);check(prefix==[v['done_hash'] for v in records.values()][:5],'replayed prefix')
    from test_runtime import exercise_failures
    failures=exercise_failures(rt,root,ctx,key,seal,records,held,groups)
    with g.writer(root,False):
        check(not g.witnesses(root,records,False),'unexpected backup');roundtrip(root,records);run.phase(root,'freeze');fr=s.seal(root,records,key,seal,True)
    with g.writer(root,False):
        run.phase(root,'score');records=s.queue(rt,root,ctx,key,seal,0,toy_guard);s.seal(root,records,key,seal,False);receipt=run.score(rt,root,fr,held,groups,toy_guard)
    with g.writer(root,False):
        run.phase(root,'audit');s.seal(root,records,key,seal,False);audit=run.audit(root,receipt,fr,held,groups,toy_guard);toy_guard(30)
    for phase in ('score','audit','fit','targets','freeze'):
        try:run.phase(root,phase)
        except ValueError:failures.append('blocked repeat '+phase)
        else:raise ValueError('repeated phase')
    proof=read(root/'scores/audit.json',audit);check(proof['verified'] and proof['decisions']==1800,'audit result');trace=read(root/'scores/report.json')['component']
    return dict(kind='artificial fixture only; no SST outcomes',outer_blocks=len(ctx),inner_models=25,dual_solver_arrays=50,students=len(records),starts=2,policies=3,architecture=TINY,training_rows=600,queries=300,
        optimizer_steps=sum(z['done']['steps'] for z in records.values()),terminal_states=len(records),verified_copies=len(g.witnesses(root,records,True)),rejected_faults=failures,closed_reservations=sum(len(list(p.glob('*.closed'))) for p in (root/'arms').glob('*/clock')),
        verified_prefix=5,decisions_checked=proof['decisions'],groups=trace['groups'],draws=trace['draws'],independent_evaluation=True,real_fits=0,real_predictions=0,real_architecture_initializations=2,
        model_runtime_matched=True,synthetic_bytes=g.allocated(root),seconds=time.monotonic()-t0,process_peak_mib=rt.tr.rss_mb())
if __name__=='__main__':
    import argparse
    p=r.add_inputs(argparse.ArgumentParser());p.add_argument('--fixture',type=Path,required=True);a=p.parse_args();summary=exercise(a);g.save(a.fixture/'synthetic.json',summary);print(json.dumps(summary,sort_keys=True))
