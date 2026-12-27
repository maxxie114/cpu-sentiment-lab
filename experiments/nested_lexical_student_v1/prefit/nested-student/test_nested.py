"""Synthetic-only checks of inner exclusion, randomized comparison, recovery and scoring isolation."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import math,copy
import pytest,torch,numpy as np
import components as g
import transfer as t
import nested as f
import nested_eval as e
from nested import c,ne,st,read,sha256,digest,encoded

def test_transitive():
    rows=[(104,105,106,107,108),(104,105,106,107),(119,104,105,106,107,120),(121,122),(122,121),(130,135),(108,109)]
    ids,r=g.split(rows,3);assert ids[0]==ids[1]==ids[2] and ids[3]==ids[4] and r['contained_pairs']==2 and r['bag_links']==1 and r['distinct_components']==4

def test_multiplicity_and_short():
    q=[(110,111,112,113)*2,(110,111,112,113),(111,112),(114,115)];assert g.relations(q)==g.check_edges(q)==({(1,0)},set())

def test_duplicate():
    with pytest.raises(ValueError):g.split([(104,)]*5)

def test_one_component():
    with pytest.raises(ValueError):g.split([(104,105,106,107),(104,105,106,107,108)],2)

def test_label_blind_groups():
    x=[(i,104,105,106) for i in range(112,132)];a,p=g.split(x);gold=[i%2 for i in range(20)];g.rotate(x,[True]*20,gold,a);g.rotate(x,[True]*20,gold[::-1],a);assert np.array_equal(g.split(x)[0],a)

def test_sham_exact():
    x=[(104+i,116,117,119) for i in range(40)];y=[i%2 for i in range(40)];roles=[i%4>=2 for i in range(40)];inner=np.array([i//20 for i in range(40)]);order,s=g.rotate(x,roles,y,inner)
    assert s['movable']==40 and all(i!=k and (y[i],roles[i],inner[i])==(y[k],roles[k],inner[k]) for i,k in enumerate(order))
    fit=dict(roles=roles,x=[[101,*r,102] for r in x],inner=inner,order=order,y=y);u,v=t.paired(fit,np.linspace(.1,.9,40));assert v['pass_variation'] and np.array_equal(np.sort(u['aligned']),np.sort(u['rotated']))
    order[0],order[22]=order[22],order[0]
    with pytest.raises(ValueError):t.paired(fit,np.arange(40)/40)

def test_mixture():
    y=torch.tensor([0,1]);p=torch.tensor([.3,.7]);a=t.soft(y,p);torch.testing.assert_close(a,torch.tensor([.65*.0175+.35*.3,.65*.9825+.35*.7]));assert abs(float(a.sum())-1)<1e-6
    with pytest.raises(ValueError):t.soft(y,torch.tensor([-1.,1.]))

def test_no_variation():
    x=[(104+i,116,117,119) for i in range(20)];y=[i%2 for i in range(20)];r=[False]*20;u=np.zeros(20);o,_=g.rotate(x,r,y,u);fit=dict(y=y,x=[[101,*v,102] for v in x],inner=u,roles=r,order=o);assert not t.paired(fit,np.full(20,.5))[1]['pass_variation']

def test_timing():
    a=read(f.HERE/'timing.json');f.precheck.guard(a);a['state_bytes']=13500001
    with pytest.raises(ValueError):f.precheck.guard(a)

def test_storage(monkeypatch,tmp_path):
    s=dict(spare=1000000000,state_cap=13500000,transfers=13500000,incidentals=12000000);monkeypatch.setattr(f.shutil,'disk_usage',lambda *_:SimpleNamespace(free=1079500000));assert f.admission(tmp_path,s)[1]==1079500000;monkeypatch.setattr(f.shutil,'disk_usage',lambda *_:SimpleNamespace(free=1079499999))
    with pytest.raises(ValueError):f.admission(tmp_path,s)

def fixture(mp):
    arch=dict(vocab_size=180,lexical=8,width=16,layers=1,heads=2,max_len=12,dropout=.1);orig=c.construct;mp.setattr(c,'construct',lambda seed:orig(seed,arch));mp.setattr(f.shutil,'disk_usage',lambda *_:SimpleNamespace(free=2*10**9))
    gen=np.random.default_rng(987);n=150;rows=[tuple(gen.integers(104,127,size=5).tolist()) for _ in range(n)];inner,graph=g.split(rows);y=gen.integers(0,2,size=n).tolist();roles=[i%4==0 for i in range(n)];order,control=g.rotate(rows,roles,y,inner);lens=[7]*n;x=[[101,*r,102] for r in rows];fit=dict(roles=roles,x=x,ids=list(range(n)),y=y,lens=lens,inner=inner,order=order)
    s=dict(arch=arch,structure=dict(components=graph,rotation=control),sample=dict(methods={'matched_block':dict(ordered_hash=c.arrayhash(fit['ids']),n=n)},lengths_digest=c.arrayhash(lens),labels_digest=c.arrayhash(y)),initial={},controls={},plans={},parent={'marker':'test'},scope='mock',spare=1000000000,state_cap=13500000,transfers=13500000,incidentals=12000000)
    for seed in f.SEEDS:
        key=str(seed);m,opt=c.construct(seed);s['initial'][key]=c.weights(m.state_dict());tr=[];prefix=[];plan=s['plans'][key]=dict(epoch_digests=[],per_epoch=1,steps=4,checkpoints=[2,4])
        for ep in range(4):
            batches=c.batches(lens,0,seed,ep);plan['epoch_digests'].append(digest(batches));batch=batches[0];c.epoch_seed(0,seed,ep);z,_=c.step(m,opt,[x[i] for i in batch],[y[i] for i in batch],ep,4);tr.append(z)
            if ep in (1,3):prefix.append(dict(step=ep+1,trace=digest(tr),rng=c.tensorhash(torch.get_rng_state())))
        s['controls'][key]=dict(name=f.oldname(seed),model=c.weights(m.state_dict()),prefixes=prefix,cache='fake')
    return s,fit,([154,155,187,202],([[101,154+i,102] for i in range(4)],[1,0,0,1]))

def test_inner_gold_absent(tmp_path,monkeypatch):
    s,fit,_=fixture(monkeypatch);old,q=t.inner_scores(tmp_path/'left',fit,s,'p',True);ix=np.flatnonzero(fit['inner']==0);gold=np.asarray(fit['y']);gold[ix]=1-gold[ix];fit['y']=gold.tolist();rows=[tuple(x[1:-1]) for x in fit['x']];fit['order'],s['structure']['rotation']=g.rotate(rows,fit['roles'],fit['y'],fit['inner']);s['sample']['labels_digest']=c.arrayhash(fit['y']);new,w=t.inner_scores(tmp_path/'right',fit,s,'p',True);assert np.array_equal(old['aligned'][ix],new['aligned'][ix]) and q['parts'][0]['primary']==w['parts'][0]['primary']

def test_no_second_fit(tmp_path,monkeypatch):
    s,fit,_=fixture(monkeypatch);d=tmp_path/'inner';x,r=t.inner_scores(d,fit,s,'p',True);monkeypatch.setattr(t.l,'fit',lambda *_:pytest.fail('repeat'));z,q=t.inner_scores(d,fit,s,'p');assert np.array_equal(x['aligned'],z['aligned']) and r==q
    with pytest.raises(FileExistsError):t.inner_scores(d,fit,s,'p',True)
    a=d/'2/alternate.npy';a.write_bytes(a.read_bytes()[:-1]);
    with pytest.raises(ValueError):t.inner_scores(d,fit,s,'p')

def test_no_partial_restart(tmp_path,monkeypatch):
    s,g0,_=fixture(monkeypatch);d=tmp_path/'existing';d.mkdir();
    with pytest.raises(ValueError,match='no restart'):f.train(d,f.ORDER[0],SimpleNamespace(pin='x',targets='y'),s,g0)

@pytest.mark.parametrize('case',['labels','inner','target','start','order','dropout'])
def test_distortion(tmp_path,monkeypatch,case):
    s,fit,_=fixture(monkeypatch);d=tmp_path/'arm';a=SimpleNamespace(pin='v',targets='u');fit['targets'],fit['seal']=t.paired(fit,np.linspace(.1,.9,len(fit['x'])))
    if case=='labels':fit['y'][0]=1-fit['y'][0]
    if case=='inner':
        fit['inner'][0]=(fit['inner'][0]+1)%5
        with pytest.raises(ValueError):t.inner_scores(tmp_path/'inner',fit,s,'v',True)
        return
    if case=='target':fit['targets']['aligned'][0]+=.15
    if case=='start':s['initial']['601']='wrong'
    if case=='order':s['plans']['601']['epoch_digests'][0]='wrong'
    if case=='dropout':s['controls']['601']['prefixes'][0]['rng']='bad'
    with pytest.raises(ValueError):f.train(d,f.ORDER[0],a,s,fit)
    assert not list(d.glob('step-*'))

def test_gate():
    a={k:dict(seeds={'601':dict(fixed=12,lost=0),'607':dict(fixed=12,lost=0)},fixed=24,lost=0,n=2350,ce_change=0.) for k in ('aligned_minus_rotated','aligned_minus_uniform')};assert all(e.gate(a).values());v=a['aligned_minus_uniform'];v['fixed']=23;assert not e.gate(a)['net_both'];v['seeds']['601']['fixed']=0;assert not e.gate(a)['strict_both_starts'];v['ce_change']=.0001;assert not e.gate(a)['log_loss_both']

def fake():
    gen=torch.Generator().manual_seed(778);q=[9,10,12,13];y=[0,1,0,0];r={}
    for i in f.SEEDS:
        for v in e.ROLES:
            name=f'{i}-{v}';r[name]=ne.make_record(torch.randn(4,2,generator=gen),y,'m',f.oldname(i) if v=='uniform' else name,'q',q)
    return r,q,y

def test_summary():
    r,q,y=fake();report=e.compute(r,q,y,192);a=e.audit(r,q,y,report,192);assert a['decisions']==24 and a['new_decisions']==16

@pytest.mark.parametrize('fault',['argmax','seed','bootstrap','ce','gate','nonbinary'])
def test_bad_evidence(fault):
    r,q,y=fake();report=e.compute(r,q,y,135);a=report['contrasts']['aligned_minus_rotated']
    if fault=='argmax':r['601-uniform']['logits'][0].reverse()
    if fault=='seed':a['seeds']['607']['lost']+=1
    if fault=='bootstrap':a['interval'][0]+=.1
    if fault=='ce':report['pooled']['aligned']['ce']+=.01
    if fault=='gate':report['consider_replication']=not report['consider_replication']
    if fault=='nonbinary':r['601-aligned']['predictions'][0]=True
    with pytest.raises(ValueError):e.audit(r,q,y,report,135)

def test_full_pipeline(tmp_path,monkeypatch):
    s,g,z=fixture(monkeypatch);controls=tmp_path/'controls';controls.mkdir();out=tmp_path/'trial'
    for t in s['controls'].values():
        r=ne.make_record(torch.tensor([[1.,0.],[0.,1.],[1.,0.],[1.,0.]]),z[1][1],t['model'],t['name'],s['parent']['marker'],z[0]);p=controls/(t['name']+'.json');p.write_bytes(encoded(r));t['cache']=sha256(p)
    a=SimpleNamespace(cache=tmp_path/'cache',previous=tmp_path/'prior',out=out,stage='lock',limit=1,controls=controls,freeze=None);monkeypatch.setattr(f,'prepare',lambda a:(s,g,z));f.execute(a);a.pin=sha256(out/'protocol.json');a.package=tmp_path/'package.zip'
    with ZipFile(a.package,'x') as zipfile:
        zipfile.writestr('protocol.json',encoded(s))
        for k in f.SOURCE:zipfile.writestr('nested-student/'+k,(f.HERE/k).read_bytes())
    a.stage='fit';a.package_sha='bad'
    with pytest.raises(ValueError):f.execute(a)
    a.package_sha=sha256(a.package);a.stage='targets';f.execute(a);a.targets=sha256(out/'targets.json')
    with pytest.raises(ValueError):f.execute(a)
    a.stage='fit';f.execute(a);a.stage='freeze'
    with pytest.raises(ValueError):f.execute(a)
    with pytest.raises(ValueError):e.evaluate(a)
    a.stage='fit';a.limit=4;f.execute(a);assert len(list(out.glob('arms/*/step-*/state.pt')))==4
    with pytest.raises(ValueError):f.execute(a)
    a.stage='freeze';f.execute(a);a.freeze=sha256(out/'freeze.json');calls=[];predict=ne.predict
    def observe(m,x,ix):calls.append(ix);return predict(m,x,ix)
    monkeypatch.setattr(ne,'predict',observe);a.stage='score';e.evaluate(a);assert len(calls)==4
    with pytest.raises(ValueError):e.evaluate(a)
    a.stage='audit';a.receipt=sha256(out/'scores/receipt.json');e.evaluate(a);assert len(calls)==4 and read(out/'scores/audit.json')['cached_decisions']==8
    p=out/'arms'/f.ORDER[1]/'step-0004/state.pt';p.write_bytes(p.read_bytes()[:-1]);
    with pytest.raises(ValueError):f.queue(a,s,g)

def test_both_exact_prior_schemas():
    full=dict(f.prev.PINS);lex={k:v for k,v in full.items() if k!='execution'};assert f.prior_links(lex,full,f.prev.PINS)
    for k in full:
        bad=dict(full);bad[k]='changed';assert not f.prior_links(lex,bad,f.prev.PINS)
    assert not f.prior_links(full,full,f.prev.PINS)
    for k in lex:
        bad=dict(lex);bad[k]='changed';assert not f.prior_links(bad,full,f.prev.PINS)
