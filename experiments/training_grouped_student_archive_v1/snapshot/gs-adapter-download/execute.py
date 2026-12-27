"""Fail-closed production CLI. No training switch, roster override or synthetic mode in 'admit'."""
from pathlib import Path
import argparse,sys,json,os,shutil
import guard as g,contracts as c
from guard import check,save,read,filehash,digest,names,tag,FOLDS

BASE={'.writer','protocol.json','lock.json','roster.json','arms','witnesses'}
READY=BASE|{'target-start.json','teachers','targets.json'}
SEALED=READY|{'freeze.json','execution.json'}

def inputs_parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('admit',*g.COMMANDS));p.add_argument('--out',type=Path,required=True)
    for n in (*c.PINS,'preflight','reader','sparse','sources','execution','cache','package'):p.add_argument('--'+n,type=Path)
    for n in ['package-sha','pin','run','targets','freeze','receipt','arm','reference-digest']:p.add_argument('--'+n)
    p.add_argument('--limit',type=int);return p

def validate_args(a):
    check(a.stage in g.COMMANDS,'unknown action');files=[getattr(a,n) for n in (*c.PINS,'preflight','reader','sparse','sources','execution','cache','package')]
    check(all(p is not None and p.is_absolute() and p.exists() and p.resolve()==p for p in files),'absolute pinned inputs required');g.protect(a.out,files)
    check(g.valid(a.package_sha) and g.valid(a.pin),'release pins')
    for field,required in [('run',a.stage!='lock'),('targets',a.stage not in ('lock','targets')),('freeze',a.stage in ('score','audit')),('receipt',a.stage=='audit'),('reference_digest',a.stage=='witness')]:
        v=getattr(a,field);check(g.valid(v) if required else v is None,'pin: '+field)
    check((a.arm in names()) if a.stage=='witness' else a.arm is None,'witness arm')
    check((type(a.limit) is int and 1<=a.limit<=30) if a.stage=='fit' else a.limit is None,'fit limit')

def phase(out,stage):
    g.clean_tree(out);wanted={'lock':{'.writer'},'targets':BASE,'fit':READY,'witness':READY,'freeze':READY,'score':SEALED,'audit':SEALED|{'scores'}};g.exact(out,wanted[stage]);check((out/'.writer').stat().st_size==0,'writer')
    if stage=='targets':g.exact(out/'arms',set());g.exact(out/'witnesses',set())
    if stage in ('score','audit','freeze'):check(len(g.prefix(out/'arms'))==30,'incomplete grid')
    if stage=='audit':
        folder=out/'scores';g.exact(folder,{'marker.json','report.json','receipt.json'}|{k+'.json' for k in names()})

def lock_run(root,binding,roster,protocol):
    phase(root,'lock');g.create(root/'arms');g.create(root/'witnesses');ph=save(root/'protocol.json',protocol);rh=save(root/'roster.json',roster)
    return save(root/'lock.json',dict(**binding,protocol=ph,roster=rh))

def verify_run(out,run,binding,roster,protocol):
    current=read(out/'lock.json',run);check(current==dict(**binding,protocol=g.hx(g.encode(protocol)),roster=g.hx(g.encode(roster))),'run binding')
    check(read(out/'protocol.json',current['protocol'])==protocol and read(out/'roster.json',current['roster'])==roster,'roster evidence')

def score(rt,root,frozen,held,groups,guard,draws=20000):
    import students as s,analysis
    phase(root,'score');folder=root/'scores';g.create(folder);pin=filehash(root/'freeze.json');models=frozen['models'];check(read(root/'freeze.json',pin)==frozen,'score freeze')
    ex=read(root/'execution.json',frozen['execution']);check(set(ex['arms'])==set(models)==set(names()) and len(set(models.values()))==30,'scoring inventory')
    index={str(k):tag(v[0]) for k,v in held.items()};marker=save(folder/'marker.json',dict(run=frozen['run'],freeze=pin,targets=frozen['targets'],indices=index,groups=tag(groups)))
    hashes={};records={}
    for name in names():
        guard(30);k,_,_=s.split(name);ix,x,y=held[k];rec=ex['arms'][name]['terminal'];p=root/'arms'/name/f"step-{rec['step']:04d}"/'state.pt'
        check(rec['model']==models[name] and filehash(p)==rec['payload'],'sealed source');state=rt.torch.load(p,weights_only=True,map_location='cpu',mmap=True);model=rt.core.Student(**rt.arch)
        check(rt.core.weights(state['model'])==models[name] and state['binding']==rec['binding'],'score payload');model.load_state_dict(state['model'],strict=True)
        logits=rt.ne.predict(model,x,list(range(len(ix))));row=rt.ne.make_record(logits,y,models[name],name,marker,ix)
        hashes[name]=save(folder/(name+'.json'),row);records[name]=row;del logits,state,model
    report=analysis.evaluate(records,held,groups,models,marker,draws);report_pin=save(folder/'report.json',report);guard(30)
    return save(folder/'receipt.json',dict(run=frozen['run'],marker=marker,freeze=pin,report=report_pin,caches=hashes))

def audit(root,receipt,frozen,held,groups,guard,draws=20000):
    # No model or forward call. A failed attempt leaves its start marker, preventing silent reruns.
    import independent
    phase(root,'audit');folder=root/'scores';rc=read(folder/'receipt.json',receipt);pin=filehash(root/'freeze.json');check(read(root/'freeze.json',pin)==frozen and rc['freeze']==pin and rc['run']==frozen['run'] and set(rc['caches'])==set(names()),'audit chain')
    expected=dict(run=frozen['run'],freeze=pin,targets=frozen['targets'],indices={str(k):tag(v[0]) for k,v in held.items()},groups=tag(groups));check(read(folder/'marker.json',rc['marker'])==expected,'query marker')
    proof=save(folder/'audit-start.json',dict(receipt=receipt,freeze=pin));records={k:read(folder/(k+'.json'),z) for k,z in rc['caches'].items()}
    report=read(folder/'report.json',rc['report']);result=independent.evaluate(records,held,groups,frozen['models'],rc['marker'],draws);independent.agree(report,result);guard(30)
    return save(folder/'audit.json',dict(receipt=receipt,freeze=pin,report=rc['report'],start=proof,decisions=result['decisions'],draw_digest=result['component']['draw_digest'],decision=result['decision'],verified=True))

def execute(a):
    root=a.out
    if a.stage=='admit':
        check(root.parent.is_dir(),'existing parent');p=c.disk(shutil.disk_usage(root.parent).free);print(json.dumps(p,sort_keys=True));return 0 if p['enough_for_staging'] else 3
    validate_args(a);protocol=g.package(a.package,a.package_sha,a.pin);first=a.stage=='lock'
    if first or a.stage=='targets':g.stage_guard(root,0,True)
    else:check(root.is_dir() and shutil.disk_usage(root).free>=c.space(30),'no recovery space')
    with g.writer(root,first):
        phase(root,a.stage)
        if first or a.stage=='targets':g.stage_guard(root,0,True)
        else:
            completed=g.prefix(root/'arms');check(len(completed)<=30,'prefix count')
            # Early rejection is only a necessary test. No capacity credited until full restoration.
            if not completed:g.stage_guard(root,0)
        mm=dict(t.split() for t in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines());check(int(Path('/sys/fs/cgroup/memory.max').read_text())==4294967296 and int(mm['anon'])+int(mm['kernel'])<2**31,'memory admission')
        import runtime as r,students as s
        rt=r.bind_runtime(a);ctx,groups,held=r.prepare(a,rt,held=a.stage in ('score','audit'));roster=r.roster(ctx,groups)
        binding=dict(package=a.package_sha,preflight=g.PREFLIGHT,initial=digest(rt.initial),runtime=digest(rt.fc.runtime()),purpose='real-training-folds')
        if first:
            print('run',lock_run(root,binding,roster,protocol));g.stage_guard(root,0,True);return 0
        verify_run(root,a.run,binding,roster,protocol)
        if a.stage=='targets':
            g.stage_guard(root,0,True);save(root/'target-start.json',dict(run=a.run,package=a.package_sha));key=r.teacher_panel(rt,root,ctx,a.run,True,stage=lambda:g.stage_guard(root,0));g.stage_guard(root,0);print('targets',key);return 0
        check(read(root/'target-start.json')==dict(run=a.run,package=a.package_sha),'target transaction');r.teacher_panel(rt,root,ctx,a.run,False,a.targets)
        guard=lambda n:g.stage_guard(root,n);records=s.queue(rt,root,ctx,a.run,a.targets,a.limit or 0,guard)
        if a.stage=='fit':print('finished prefix',len(records),'of 30');return 0
        if a.stage=='witness':
            check(a.arm in records and not sys.stdin.isatty(),'verified input stream required');key=g.receipt(root/'witnesses'/(a.arm+'.json'),root,a.arm,records[a.arm],sys.stdin.buffer,a.reference_digest)
            g.witnesses(root,records,False);guard(len(records));print('witness',key);return 0
        if a.stage!='freeze':g.pin(root/'freeze.json',a.freeze)
        fr=s.seal(root,records,a.run,a.targets,a.stage=='freeze');guard(30)
        if a.stage=='freeze':print('freeze',filehash(root/'freeze.json'));return 0
        if a.stage=='score':print('receipt',score(rt,root,fr,held,groups,guard));return 0
        check(a.stage=='audit','command');print('audit',audit(root,a.receipt,fr,held,groups,guard));return 0

if __name__=='__main__':sys.exit(execute(inputs_parser().parse_args()))
