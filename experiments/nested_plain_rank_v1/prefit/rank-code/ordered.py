"""Bounded, training-only reassignment experiment. Never executes a parent CLI."""
from pathlib import Path
from zipfile import ZipFile
import argparse,hashlib,shutil,os
import torch
import replicate as r
from replicate import c,cc,fc,st,l,tr,ne,sha256,digest,check,encoded,save_new,read
import stratum as t

HERE=Path(__file__).resolve().parent
DESIGN='fc0969671c951391ebd8128ca26e356e68dbb0392b2075ca2dc155e649f1e9f1'
PROPOSAL='38d358e05c33ccb5a8f1d21369dedf4495d888df5bbce8159b4d18a8fbfe7710'
PARENT='bc9a2cf4ea53541438ac6e68b215b675f31bb201618dc1bd537a4cc33b2cc89f'
TARGETS='8ae330f021e1d700cb65fec90b2c1e2e79f7d7e1e47df0d0eb20f836470a3808'
FREEZE='fb9475b4da08dc02851858b1604bdd59930086545aadff81c4015857ade9f5f6'
AUDIT='35c3e4ee44fdac4a5e299acbb1c041b8ebf5f72f1d0b6de75f7420d416b524f9'
SEEDS=('601','607');CONTROLS=('aligned','rotated','uniform');CODE=('DESIGN.md','stratum.py','ordered.py','assess.py','test_ordered.py')

def slot(seed,mode='aligned'):return f'1-{seed}-{mode}'
def new(seed):return slot(seed,'plain_rank')
def checked(p,h):return read(c.prior.pin(p,h))
def hashed(v):return hashlib.sha256(encoded(v)).hexdigest()

def budget(out,saved):
    check(saved in (0,1,2),'state count');free=shutil.disk_usage(out).free;need=1072500000-saved*13500000
    check(free>=need,'reserve');return free,need


def parent(a):
    p=a.parent;pr=checked(p/'protocol.json',PARENT);fr=checked(p/'freeze.json',FREEZE);ex=checked(p/'execution.json',fr['execution']);target=checked(p/'targets.json',TARGETS)
    check(pr['base']=='8300039993b851443c2954937e7c1fd6b98653f7' and ex['protocol']==target['protocol']==fr['protocol']==PARENT and ex['targets']==fr['targets']==TARGETS,'parent history')
    check(pr['original_dev_opened'] is False and pr['original_test_opened'] is False and pr['pretrained_teacher'] is False and pr['seeds']==[601,607] and pr['lexical_supervision'] is True,'parent scope')
    for seed in SEEDS:
        streams=set()
        for m in CONTROLS:
            key=slot(seed,m);rec=ex['arms'][key];z=rec['done'];streams.add((z['trace'],rec['midpoint']['trace'],rec['terminal']['rng']))
            check(fr['models'][key]==z['model'] and z['steps']==1184 and z['initial']==pr['initial'][seed] and z['history']==hashed(rec['terminal']),'prior state')
        check(len(streams)==1 and ex['arms'][slot(seed)]['done']['charged_s']<90,'reference stream and timing')
    return pr,ex,fr,target['folds']['1']


def prepare(a,held=False):
    import cpu_sentiment.repr_model as rm
    pin=c.prior.pin;pin(HERE/'DESIGN.md',DESIGN);pin(a.reference,PROPOSAL);pr,ex,fr,old=parent(a)
    baseline=checked(a.baseline,pr['student']);pilot=checked(a.pilot_spec,pr['pilot']);lex=checked(a.lexical,pr['lexical']);ref=checked(c.prior.HERE/'aggregate.json',pr['sparse'])
    for mod in (c,st,ne):pin(Path(mod.__file__),baseline['source'][Path(mod.__file__).name])
    for mod in (fc,st.engine):pin(Path(mod.__file__),baseline['execution_helpers'][Path(mod.__file__).stem])
    for mod in (cc,tr):pin(Path(mod.__file__),pilot['source'][Path(mod.__file__).name])
    pin(Path(l.__file__),lex['source']['linear.py']);pin(Path(c.prior.__file__),baseline['prior_source']);pin(Path(r.__file__),pr['source']['replicate.py'])
    source=checked(a.cache/'lock.json',baseline['cache_lock'])['sources']['pr27_source']
    check(len(source)==73 and source=={p.name:sha256(p) for p in Path(rm.__file__).parent.glob('*.py')},'PR27')
    check(pr['runtime']==fc.runtime() and pr['arch']==c.ARCH and pr['initial']==baseline['initial'] and tr.MIX==.35 and c.SMOOTH==.035 and l.ALPHA==.25 and c.EPOCHS==4 and c.BATCH==192 and st.MAX_BYTES==13500000 and st.CAP==180 and st.WINDOW==90,'method')
    plan=checked(Path(r.__file__).parent/'rosters.json',pr['source']['rosters.json'])['remaining_folds'][0]
    data=c.prior.load(a.cache);shape,fit,query=r.construct(data,ref,baseline,plan,1,held)
    check(shape==pr['folds']['1'] and shape['fit']==56718 and shape['queries']==1244 and shape['extra_drops']==2 and shape['inner']['distinct_components']==18591,'roster')
    check(shape['rotation']['groups']==1070 and shape['rotation']['singleton_groups']==112,'strata')
    binding=digest(dict(protocol=PARENT,fold=1,ordered=shape['ordered_hash']))
    saved,record=tr.inner_scores(a.parent/'teachers'/'1',fit,r.adapt(shape),binding,False)
    check(record==old and old['summary']['pass_variation'],'inner target hashes')
    s=dict(name='plain-rank-v1',source={k:sha256(HERE/k) for k in CODE},proposal=PROPOSAL,base=pr['base'],replication=PARENT,parent_targets=TARGETS,parent_freeze=FREEZE,parent_execution=fr['execution'],parent_audit=AUDIT,lexical=pr['lexical'],baseline=pr['student'],pilot_spec=pr['pilot'],fold=1,queries=shape['queries'],fit=shape['fit'],ordered=shape['ordered_hash'],membership=shape['fit_hash'],query_hash=shape['query_hash'],assignment=shape['inner']['assignment'],roles=shape['role_digest'],groups=1070,singletons=112,rotation_mean=old['summary']['mean_abs_change'],rotation_changed=old['summary']['changed'],ratio_target=old['summary']['digests']['aligned'],plain_view=True,relative_floor=.10,slot_floor=.25,epsilon=1.e-5,both_solvers=True,primary='plain_rank_minus_aligned',order=[new(k) for k in SEEDS],initial=pr['initial'],per_arm=1184,midpoint=592,cap=180,window=90,parameters=1062786,storage=1072500000,spare=1000000000,cached_controls=[slot(seed,m) for seed in SEEDS for m in CONTROLS],original_dev_opened=False,original_test_opened=False,nominee='unchanged seed201',scope='Previously inspected training fold 1 only; no nomination or independent benchmark.')
    return s,pr,ex,fit,query,saved,old


def package(a,s):
    check(a.pin and a.package and a.package_sha,'archive binding');check(checked(a.out/'protocol.json',a.pin)==s,'local protocol')
    with ZipFile(c.prior.pin(a.package,a.package_sha)) as z:
        check(len(set(z.namelist()))==len(z.namelist()) and z.read('protocol.json')==encoded(s),'protocol in archive')
        for key in CODE:check(z.read('rank-code/'+key)==(HERE/key).read_bytes(),'bound source')


def targets(a,pr,fit,original,old,create=False):
    d=a.out/'plain';path=a.out/'assignment.json'
    if create:check(not path.exists() and not d.exists(),'already attempted')
    else:check(a.assignment and path.is_file(),'assignment required');prior=checked(path,a.assignment)
    first,second,records=t.plain_inner(d,fit,pr['folds']['1'],old,a.pin,create)
    values,z=t.compare(fit,original,first,second,old['summary']);shape=pr['folds']['1']['rotation']
    check(all(row['groups']==shape['groups'] and row['singletons']==shape['singleton_groups'] for row in z['solutions'].values()),'stratum shape')
    result=dict(protocol=a.pin,parent_targets=TARGETS,parts=records,summary=z)
    if create:
        save_new(path,encoded(result));print('assignment',sha256(path),'admitted',z['admitted'],flush=True)
    else:check(result==prior,'assignment integrity');check(z['admitted'],'weak displacement: no student')
    fit['targets']={'aligned':values};fit['seal']={'digests':{'aligned':z['solutions']['newton']['probability_hash']}}
    return result


def history(p,rec):
    t=rec['terminal'];file=p/f"step-{t['step']:04d}"/'state.pt'
    state=torch.load(c.prior.pin(file,t['payload']),weights_only=True,map_location='cpu',mmap=True);hist=state['trace']
    check(state['binding']==t['binding'] and len(hist)==t['step']==state['step'] and digest(hist)==t['trace'] and digest(hist[:rec['midpoint']['step']])==rec['midpoint']['trace'],'parent trace')
    return hist


def compare_stream(z,ref):
    for k in ('midpoint','terminal'):
        check(all(z[k][v]==ref[k][v] for v in ('step','trace','rng')),'stochastic comparison')
    check(z['done']['initial']==ref['done']['initial'] and z['done']['target']!=ref['done']['target'] and z['done']['model']!=ref['done']['model'],'distinct treatment')


def run_pair(a,pr,ex,fit,allow=False):
    root=a.out/'students';a.targets=a.assignment
    if allow:root.mkdir(exist_ok=True)
    check(root.is_dir() and {d.name for d in root.iterdir()}<={new(k) for k in SEEDS},'arm inventory')
    rows={};count=0
    for i,seed in enumerate(SEEDS):
        outer=new(seed);inner=slot(seed);ref=ex['arms'][inner];d=root/outer
        if not (d/'done.json').exists():
            check(allow and not d.exists() and not any((root/new(k)).exists() for k in SEEDS[i+1:]),'partial, out of order or missing')
            free,need=budget(a.out,i);print('next',outer,free,need,flush=True)
            expected=history(a.parent/'arms'/inner,ref);r.train(d,inner,a,pr,fit,expected);count+=1
        z,trace=r.inspect(d,inner,a,pr,fit);compare_stream(z,ref);rows[outer]=z
    check(not allow or count>0,'already complete')
    return dict(protocol=a.pin,assignment=a.assignment,parent=FREEZE,arms=rows)


def freeze(ex):
    return dict(protocol=ex['protocol'],assignment=ex['assignment'],execution=hashed(ex),parent=FREEZE,models={k:v['terminal']['model'] for k,v in ex['arms'].items()},original_dev_opened=False,original_test_opened=False)


def parser():
    p=argparse.ArgumentParser()
    for arg in ('out','cache','parent','baseline','pilot-spec','lexical','reference'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--pin');p.add_argument('--package',type=Path);p.add_argument('--package-sha');p.add_argument('--assignment');return p


def guard(a):
    out=a.out;check(out.absolute()==out.resolve(),'output path')
    for path in (a.parent,a.cache,HERE,a.baseline.parent,a.pilot_spec.parent,a.lexical.parent,a.reference.parent):
        x=path.resolve();check(out.resolve()!=x and x not in out.resolve().parents and out.resolve() not in x.parents,'overlap')
    check(not out.exists() if a.stage=='lock' else (out/'protocol.json').is_file(),'stage location')
    if out.exists():check(not any(f.is_symlink() for f in out.rglob('*')),'output link')


def execute(a):
    guard(a)
    with fc.writer(a.out):
        check(not (a.out/'freeze.json').exists() and not (a.out/'scores').exists(),'frozen')
        budget(a.out,len(list(a.out.glob('students/*/step-*/state.pt'))));s,pr,ex,fit,_,saved,old=prepare(a)
        if a.stage=='lock':save_new(a.out/'protocol.json',encoded(s));print('lock',sha256(a.out/'protocol.json'));return
        package(a,s)
        if a.stage=='targets':
            check(not (a.out/'students').exists(),'late targets');targets(a,pr,fit,saved,old,True);return
        targets(a,pr,fit,saved,old)
        if a.stage=='fit':run_pair(a,pr,ex,fit,True);return
        check(a.stage=='freeze','phase');record=run_pair(a,pr,ex,fit);fc.bind(a.out/'execution.json',record);save_new(a.out/'freeze.json',encoded(freeze(record)));print('execution',sha256(a.out/'execution.json'),'freeze',sha256(a.out/'freeze.json'))

if __name__=='__main__':
    p=parser();p.add_argument('stage',choices=('lock','targets','fit','freeze'));args=p.parse_args();fc.cpu(2);execute(args)
