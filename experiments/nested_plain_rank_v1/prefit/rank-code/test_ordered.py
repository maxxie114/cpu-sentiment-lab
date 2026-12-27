"""Synthetic fixtures only. Real parent outcomes are not needed to run any test."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import itertools,math
import numpy as np
import torch,pytest
import ordered as o
import assess as ev
from ordered import c,cc,l,tr,t,r,read,digest,sha256,encoded,new,slot,SEEDS,CONTROLS,ne


def make(n=210):
    gen=np.random.default_rng(720);rows=[tuple(gen.integers(104,139,size=6).tolist()) for _ in range(n)];inner,proof=cc.split(rows);roles=[i%4==0 for i in range(n)];y=gen.integers(0,2,size=n).tolist();order,rot=cc.rotate(rows,roles,y,inner);ids=list(range(n));lens=[8]*n
    f=dict(x=[[101,*w,102] for w in rows],y=y,roles=roles,order=order,lens=lens,inner=inner,ids=ids)
    shape=dict(fit=n,ordered_hash=cc.digest(ids),labels_digest=cc.digest(y),lengths_digest=cc.digest(lens),token_commitment=digest(rows),inner=proof,rotation=rot,schedules={})
    for seed in SEEDS:
        plans=[c.batches(lens,1,int(seed),i) for i in range(4)];shape['schedules'][seed]=dict(per_epoch=len(plans[0]),updates=len(plans[0])*4,passes=list(map(digest,plans)))
    return f,shape


def test_same_order():
    f,_=make();p=np.linspace(.01,.99,len(f['ids']));a=p.astype('f4');m,_=t.reassignment(f,a,p);assert np.array_equal(a,m)

def test_assignment_per_stratum():
    f,_=make();p=np.random.default_rng(1).uniform(size=len(f['y']));v=p.astype('f4');m,_=t.reassignment(f,v,1-p)
    assert np.count_nonzero(v!=m)>100
    for ids in t.grouping(f).values():assert sorted(v[ids].tolist())==sorted(m[ids].tolist())

def test_singleton():
    f,_=make();f['lens'][0]+=1;f['x'][0].insert(1,122);b=np.linspace(0,1,len(f['y']));a=b.astype('f4');z,q=t.reassignment(f,a,1-b);assert q['singletons']>=1 and z[0]==a[0]

def test_tied():
    f,_=make();a=np.linspace(0,1,len(f['y']),dtype='f4');b=np.zeros(len(a));z,q=t.reassignment(f,a,b);assert q['plain_ties']==len(a)-len(t.grouping(f));assert np.array_equal(z,t.reassignment(f,a,b)[0])

def test_assignment_detection():
    f,_=make();p=np.linspace(.01,.99,len(f['ids']));a=p.astype('f4');ids=list(t.grouping(f).values());x,y=ids[0][:2];v=a.copy();v[x],v[y]=v[y],v[x]
    with pytest.raises(ValueError,match='order'):t.verify_assignment(f,a,p,v)
    v=a.copy();x,y=ids[0][0],ids[1][0];v[x],v[y]=v[y],v[x]
    with pytest.raises(ValueError,match='mass'):t.verify_assignment(f,a,p,v)

@pytest.mark.parametrize('which',['invalid','length','dtype','size'])
def test_invalid(which):
    f,_=make();p=np.linspace(.01,.99,len(f['ids']));a=p.astype('f4')
    if which=='invalid':p[0]=np.nan
    if which=='length':f['lens'][0]+=1
    if which=='dtype':a=a.astype('f8')
    if which=='size':p=p[:-1]
    with pytest.raises(ValueError):t.reassignment(f,a,p)

def test_two_floors():
    assert t.passes(100,25,.025,.25) and not t.passes(100,24,.5,.25) and not t.passes(100,26,.024,.25);assert not t.passes(56718,14179,.05,.24) and t.passes(56718,14180,.05,.24)

def test_weak_alternate():
    f,_=make();p=np.linspace(0,1,len(f['ids']));v,s=tr.paired(f,p);_,q=t.compare(f,v,1-p,p,s);assert q['solutions']['newton']['pass_displacement'] and not q['admitted']

def test_component_exclusion(tmp_path):
    f,shape=make();_,s=tr.inner_scores(tmp_path/'origin',f,r.adapt(shape),'p',True);sel=f['inner']==2
    p,_,_=t.plain_inner(tmp_path/'a',f,shape,s,'k',True)
    f['y']=[(1-y if sel[i] else y) for i,y in enumerate(f['y'])]
    q,_,_=t.plain_inner(tmp_path/'b',f,shape,s,'k',True);assert np.array_equal(p[sel],q[sel]);assert np.any(p[~sel]!=q[~sel])

def test_solver_readonly(tmp_path,monkeypatch):
    f,shape=make();_,s=tr.inner_scores(tmp_path/'origin',f,r.adapt(shape),'p',True)
    p,_,_=t.plain_inner(tmp_path/'a',f,shape,s,'k',True);monkeypatch.setattr(l,'fit',lambda *_:pytest.fail('repeated fit'));q,_,_=t.plain_inner(tmp_path/'a',f,shape,s,'k',False);assert np.array_equal(p,q)
    (tmp_path/'a/3/newton.npy').write_bytes(b'invalid')
    with pytest.raises(ValueError):t.plain_inner(tmp_path/'a',f,shape,s,'k',False)

def test_disjoint(tmp_path):
    a=SimpleNamespace(out=tmp_path/'old'/'sub',parent=tmp_path/'old',cache=tmp_path/'cache',baseline=tmp_path/'s'/'lock',pilot_spec=tmp_path/'a'/'lock',lexical=tmp_path/'l'/'lock',reference=tmp_path/'p'/'ref',stage='lock')
    with pytest.raises(ValueError,match='overlap'):o.guard(a)

def test_stop_before_student(tmp_path,monkeypatch):
    a=SimpleNamespace(out=tmp_path,pin='p');f,shape=make();p=np.linspace(0,1,len(f['ids']));saved,s=tr.paired(f,p);prior={'summary':s};pr={'folds':{'1':shape}}
    def weak(folder,*args):
        if args[-1]:folder.mkdir()
        return p,p,[]
    monkeypatch.setattr(t,'plain_inner',weak);proof=o.targets(a,pr,f,saved,prior,True);a.assignment=sha256(tmp_path/'assignment.json');assert not proof['summary']['admitted']
    with pytest.raises(ValueError,match='weak displacement'):o.targets(a,pr,f,saved,prior)
    assert not (tmp_path/'students').exists()

def test_admission(monkeypatch,tmp_path):
    for j in range(3):
        need=1072500000-j*13500000;monkeypatch.setattr(o.shutil,'disk_usage',lambda *_:SimpleNamespace(free=need));assert o.budget(tmp_path,j)==(need,need);monkeypatch.setattr(o.shutil,'disk_usage',lambda *_:SimpleNamespace(free=need-1))
        with pytest.raises(ValueError):o.budget(tmp_path,j)

def test_ledger(tmp_path):
    (tmp_path/'0000.open').write_bytes(encoded(dict(binding='k',prior=0.,maximum=90.)));assert o.st.clock(tmp_path,'k')==(90.,1)

def test_finite_law():
    v=np.array([[1,-1],[1,0],[-1,-1],[1,1]]);draws=sorted(sum(d)/8 for d in itertools.product([0,1,-2,2],repeat=4));assert ev.distribution(v)==ev.direct({'+-':1,'+0':1,'--':1,'++':1})==[draws[math.ceil(len(draws)*x)-1] for x in (.025,.975)]

def test_law_constant():
    assert ev.distribution(np.zeros((100,2),dtype='i8'))==[0.,0.];assert ev.direct({'++':4})==[1.,1.]

def sample():
    ix=list(range(30));y=[0,1]*15;g=torch.Generator().manual_seed(812);data={}
    for k in ev.ARMS:
        v=torch.randn(len(ix),2,generator=g);v[0]=0;data[k]=ne.make_record(v,y,'m',k,'h',ix)
    return ix,y,data

def test_cache_panel():
    ix,y,data=sample();q=ev.panel(data,ix,y);v=ev.audit(data,ix,y,q);assert v['new_decisions']==60 and v['cached_decisions']==180

@pytest.mark.parametrize('change',['indices','bool','tie','interval','loss','seed','contrast','promotion','missing'])
def test_cache_detect(change):
    ix,y,d=sample();q=ev.panel(d,ix,y);z=d[new('601')]
    if change=='indices':z['indices']='wrong'
    if change=='bool':z['predictions'][0]=False
    if change=='tie':z['predictions'][0]=1
    if change=='interval':q['contrasts']['aligned']['interval'][1]+=.04
    if change=='loss':q['pooled']['uniform']['ce']+=.1
    if change=='seed':q['contrasts']['aligned']['seeds']['607']['fixed']+=1
    if change=='contrast':q['contrasts']['rotated']['lost']+=1
    if change=='promotion':q['selection']=True
    if change=='missing':del d[slot('607')]
    with pytest.raises(ValueError):ev.audit(d,ix,y,q)

def test_mock_roundtrip(tmp_path,monkeypatch):
    arch=dict(vocab_size=180,lexical=8,width=16,layers=1,heads=2,max_len=12,dropout=.1);orig=c.construct;monkeypatch.setattr(c,'construct',lambda seed:orig(seed,arch));monkeypatch.setattr(o.shutil,'disk_usage',lambda *_:SimpleNamespace(free=2000000000))
    f,z=make();pr=dict(folds={'1':z},arch=arch,initial={seed:c.weights(c.construct(int(seed))[0].state_dict()) for seed in SEEDS})
    out=tmp_path/'out';a=SimpleNamespace(out=out,cache=tmp_path/'cache',parent=tmp_path/'parent',lexical=tmp_path/'l'/'lock',baseline=tmp_path/'s'/'lock',pilot_spec=tmp_path/'t'/'lock',reference=tmp_path/'ref'/'plan',stage='lock',freeze=None)
    oldf=dict(f);saved,proof=tr.inner_scores(tmp_path/'inner',f,r.adapt(z),'old',True);saved,proof['summary']=tr.paired(f,np.random.default_rng(33).uniform(size=len(f['y'])))
    oldf.update(targets=saved,seal=proof['summary']);ex={'arms':{}};(a.parent/'arms').mkdir(parents=True);ap=SimpleNamespace(pin='old',targets='old')
    for seed in SEEDS:
        name=slot(seed);d=a.parent/'arms'/name;r.train(d,name,ap,pr,oldf,None);ex['arms'][name]=r.inspect(d,name,ap,pr,oldf)[0]
    ix,y,prior=sample();s={'name':'mock'};held=(ix,([[101,108+i,102] for i in ix],y))
    monkeypatch.setattr(o,'prepare',lambda *args:(s,pr,ex,f,held,saved,proof));monkeypatch.setattr(ev,'reference',lambda *args:({k:z for k,z in prior.items() if 'plain_rank' not in k},{}));o.execute(a);a.pin=sha256(out/'protocol.json');a.package=tmp_path/'pre.zip'
    with ZipFile(a.package,'x') as zp:
        zp.writestr('protocol.json',encoded(s))
        for k in o.CODE:zp.writestr('rank-code/'+k,(o.HERE/k).read_bytes())
    a.stage='targets';a.package_sha='bad'
    with pytest.raises(ValueError):o.execute(a)
    a.package_sha=sha256(a.package);o.execute(a);a.assignment=sha256(out/'assignment.json');assert read(out/'assignment.json')['summary']['admitted']
    with pytest.raises(ValueError):o.execute(a)
    monkeypatch.setattr(l,'fit',lambda *_:pytest.fail('duplicate lexical fit'));a.stage='freeze'
    with pytest.raises(ValueError):o.execute(a)
    with pytest.raises(ValueError):ev.evaluate(a)
    a.stage='fit';o.execute(a);assert len(list(out.glob('students/*/step-*/state.pt')))==2
    with pytest.raises(ValueError):o.execute(a)
    a.stage='freeze';o.execute(a);a.freeze=sha256(out/'freeze.json');a.stage='score';calls=[];orig_score=ne.predict
    def counted(m,x,ix):
        assert type(m)==c.Student;calls.append(1);return orig_score(m,x,ix)
    monkeypatch.setattr(ne,'predict',counted);ev.evaluate(a)
    with pytest.raises(ValueError):ev.evaluate(a)
    a.receipt=sha256(out/'scores/receipt.json');a.stage='audit';ev.evaluate(a);assert len(calls)==2 and read(out/'scores/audit.json')['new_decisions']==60
    with pytest.raises(ValueError):ev.evaluate(a)
    v=read(out/'execution.json')['arms'][new('601')];v['terminal']['trace']='wrong'
    with pytest.raises(ValueError):o.compare_stream(v,ex['arms'][slot('601')])
