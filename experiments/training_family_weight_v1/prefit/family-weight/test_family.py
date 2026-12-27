"""CPU tests with artificial data only; no historical or training data required."""
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZipFile
import math
import pytest,numpy as np,torch
import families as ff
import fw as f
import fw_eval as e
from fw import st,ne,c,digest,sha256,encoded,read
from test_engine import check_same


def example():
    t=[(1,2,3,4,5,6,7),(8,9,10,11,12),(1,2,3,4,22),(1,2,3,4),(2,3,4,5),(3,4,5,6),(4,5,6,7),(8,9,10,11),(1,2,3),(1,3,4,6)];return t,[True]*3+[False]*7,[1]*len(t)

def test_membership():
    t,r,y=example();links=ff.contain(t,r);assert links[3]=={0,2} and links[4]=={0} and 8 not in links and 9 not in links
    w,s=ff.construct(t,r,y);assert s['eligible']==4 and s['families']==2 and s['strata']==1 and s['max_family']==3 and s['multi']==s['short']==s['unlinked_long']==1
    assert np.isclose(w['family'][7]/w['family'][6],math.sqrt(3)) and sorted(w['family'])==sorted(w['rotated']) and s['mass_cv']['family']<s['mass_cv']['uniform']
    for i in (0,1,2,3,8,9):assert w['family'][i]==w['rotated'][i]==1.

def test_repetitions_once():
    t=[(1,2,3,4,1,2,3,4),(1,2,3,4)];r=[True,False];assert ff.trie_links(t,r)=={(1,0)};w,s=ff.construct(t,r,[1,1]);assert s['eligible']==1 and s['max_family']==1

def test_labels_stratified():
    t,r,y=example();y[7]=0;w,s=ff.construct(t,r,y);assert s['strata']==2 and w['family'][7]==1. and np.array_equal(w['family'],w['rotated'])

def test_input_duplicates():
    t,r,y=example();t[-1]=t[0]
    with pytest.raises(ValueError):ff.construct(t,r,y)

def test_wrong_fold():
    old={'folds':[dict(methods={'matched_block':dict(fit_hash='k',exposed_phrases_left=j)}) for j in [0,2,2,1,1]]};prior={'folds':[dict(methods={'purged':dict(fit_hash='k')})]*5};f.compatible(old,prior);old['folds'][3]['methods']['matched_block']['exposed_phrases_left']=0
    with pytest.raises(ValueError):f.compatible(old,prior)

def fixture(mp):
    arch=dict(vocab_size=180,lexical=8,width=16,layers=1,heads=2,max_len=12,dropout=.1);base=c.construct;mp.setattr(c,'construct',lambda seed:base(seed,arch));mp.setattr(f.shutil,'disk_usage',lambda *_:SimpleNamespace(free=2000000000))
    n=16;x=[[101,104+i,158,102] for i in range(n)];y=[i%2 for i in range(n)];lens=[4]*n;w=np.asarray([.7,1.3,1.3,.7]*4,dtype='<f4');weights={'family':w,'rotated':w[::-1].copy()[np.roll(np.arange(n),1)]}
    fit=dict(x=x,y=y,lens=lens,ids=list(range(n)),weights=weights);p=dict(epoch_digests=[],per_epoch=1,steps=4,checkpoints=[2,4]);sp=dict(scope='synthetic',arch=arch,plans={},initial={},controls={},parent={'marker':'old'},sample=dict(methods={'matched_block':dict(n=n,ordered_hash=c.arrayhash(fit['ids']))},lengths_digest=c.arrayhash(lens),labels_digest=c.arrayhash(y)),weighting={'digests':{v:ff.weight_hash(w) for v,w in weights.items()}},spare=1000000000,transfers=112000000,incidentals=15000000,state_cap=13500000)
    for seed in f.SEEDS:
        key=str(seed);model,opt=c.construct(seed);sp['initial'][key]=c.weights(model.state_dict());plan=sp['plans'][key]=dict(p,epoch_digests=[]);tr=[];prefix=[]
        for ep in range(4):
            batches=c.batches(lens,0,seed,ep);plan['epoch_digests'].append(digest(batches));batch=batches[0];c.epoch_seed(0,seed,ep);z,stats=c.step(model,opt,[x[i] for i in batch],[y[i] for i in batch],ep,4);tr.append(z)
            if ep in [1,3]:prefix.append(dict(step=ep+1,trace=digest(tr),rng=c.tensorhash(torch.get_rng_state())))
        sp['controls'][key]=dict(name=f.oldname(seed),model=c.weights(model.state_dict()),prefixes=prefix,cache='fake')
    return sp,fit,([20,22,27,32],([[101,150+i,102] for i in range(4)],[1,0,0,1]))

def test_loss_formula(monkeypatch):
    sp,g,_=fixture(monkeypatch);m,opt=c.construct(601);c.epoch_seed(0,601,0);ids,mask=c.batchize(g['x']);v=torch.nn.functional.cross_entropy(m(ids,mask),torch.tensor(g['y']),reduction='none',label_smoothing=.035);expected=float((v*torch.ones(16)*2).mean().detach());c.epoch_seed(0,601,0);_,values=f.step(m,opt,g['x'],g['y'],np.full(16,2.),0,4);assert values[0]==pytest.approx(expected)

def test_restore_exact(tmp_path,monkeypatch):
    s,fit,_=fixture(monkeypatch);a,b=tmp_path/'a',tmp_path/'b';name=f.ORDER[0];f.train(a,name,'x',s,fit);f.train(b,name,'x',s,fit,1);torch.rand(12);f.train(b,name,'x',s,fit);get=lambda d:torch.load(d/'step-0004/state.pt',map_location='cpu',weights_only=True)
    check_same(get(a),get(b));f.inspect(b,name,'x',s)
    with pytest.raises(ValueError):f.train(b,name,'x',s,fit)

@pytest.mark.parametrize('what',['weight','start','schedule','index','labels','prefix'])
def test_training_drift(tmp_path,monkeypatch,what):
    s,g,_=fixture(monkeypatch)
    if what=='weight':g['weights']['family'][1]=0.
    if what=='start':s['initial']['601']='other'
    if what=='schedule':s['plans']['601']['epoch_digests'][0]='other'
    if what=='index':g['ids'].reverse()
    if what=='labels':g['y'][0]=1
    if what=='prefix':s['controls']['601']['prefixes'][0]['trace']='other'
    with pytest.raises(ValueError):f.train(tmp_path,f.ORDER[0],'pin',s,g)
    assert not list(tmp_path.glob('step-*'))

def test_storage(tmp_path,monkeypatch):
    s,g,_=fixture(monkeypatch);assert f.admission(tmp_path,s)[1]==1235000000;monkeypatch.setattr(f.shutil,'disk_usage',lambda *_:SimpleNamespace(free=1234999999))
    with pytest.raises(ValueError):f.admission(tmp_path,s)

def test_ledger(tmp_path):
    (tmp_path/'0000.open').write_bytes(encoded(dict(prior=0.,maximum=90.,binding='a')));assert st.clock(tmp_path,'a')==(90.,1)
    with pytest.raises(ValueError):st.clock(tmp_path,'b')

def fake():
    gen=torch.Generator().manual_seed(778);q=[9,10,12,13];y=[0,1,0,0];r={}
    for i in f.SEEDS:
        for v in e.ROLES:
            name=f'{i}-{v}';r[name]=ne.make_record(torch.randn(4,2,generator=gen),y,'m',f.oldname(i) if v=='uniform' else name,'q',q)
    return r,q,y

def test_summary():
    r,q,y=fake();report=e.compute(r,q,y,192);a=e.audit(r,q,y,report,192);assert a['decisions']==24 and a['new_decisions']==16

def test_gate():
    a={k:dict(seeds={'601':dict(fixed=6,lost=0),'607':dict(fixed=6,lost=0)},fixed=12,lost=0,n=2350,ce_change=0.) for k in ('family_minus_rotated','family_minus_uniform')};assert all(e.gate(a).values());v=a['family_minus_uniform'];v['fixed']=11;assert not e.gate(a)['net_both'];v['seeds']['601']['fixed']=0;assert not e.gate(a)['strict_both_starts'];v['ce_change']=.0002;assert not e.gate(a)['log_loss_both']

@pytest.mark.parametrize('fault',['argmax','seed','bootstrap','ce','gate','nonbinary'])
def test_bad_evidence(fault):
    r,q,y=fake();report=e.compute(r,q,y,135);a=report['contrasts']['family_minus_rotated']
    if fault=='argmax':r['601-uniform']['logits'][0].reverse()
    if fault=='seed':a['seeds']['607']['lost']+=1
    if fault=='bootstrap':a['interval'][0]+=.1
    if fault=='ce':report['pooled']['family']['ce']+=.01
    if fault=='gate':report['consider_replication']=not report['consider_replication']
    if fault=='nonbinary':r['601-family']['predictions'][0]=True
    with pytest.raises(ValueError):e.audit(r,q,y,report,135)

def test_full_pipeline(tmp_path,monkeypatch):
    s,g,z=fixture(monkeypatch);controls=tmp_path/'controls';controls.mkdir();out=tmp_path/'trial'
    for t in s['controls'].values():
        r=ne.make_record(torch.tensor([[1.,0.],[0.,1.],[1.,0.],[1.,0.]]),z[1][1],t['model'],t['name'],'old',z[0]);p=controls/(t['name']+'.json');p.write_bytes(encoded(r));t['cache']=sha256(p)
    a=SimpleNamespace(cache=tmp_path/'cache',previous=tmp_path/'prior',out=out,stage='lock',limit=1,controls=controls,freeze=None);monkeypatch.setattr(f,'prepare',lambda a:(s,g,z));f.execute(a);a.pin=sha256(out/'protocol.json');a.package=tmp_path/'package.zip'
    with ZipFile(a.package,'x') as zipfile:
        zipfile.writestr('protocol.json',encoded(s))
        for k in f.CODE:zipfile.writestr('family-weight/'+k,(f.HERE/k).read_bytes())
    a.stage='fit';a.package_sha='bad'
    with pytest.raises(ValueError):f.execute(a)
    a.package_sha=sha256(a.package);f.execute(a);a.stage='freeze'
    with pytest.raises(ValueError):f.execute(a)
    with pytest.raises(ValueError):e.evaluate(a)
    a.stage='fit';a.limit=4;f.execute(a);assert len(list(out.glob('arms/*/step-*/state.pt')))==8
    with pytest.raises(ValueError):f.execute(a)
    a.stage='freeze';f.execute(a);a.freeze=sha256(out/'freeze.json');calls=[];predict=ne.predict
    def observe(m,x,ix):calls.append(ix);return predict(m,x,ix)
    monkeypatch.setattr(ne,'predict',observe);a.stage='score';e.evaluate(a);assert len(calls)==4
    with pytest.raises(ValueError):e.evaluate(a)
    a.stage='audit';a.receipt=sha256(out/'scores/receipt.json');e.evaluate(a);assert len(calls)==4 and read(out/'scores/audit.json')['cached_decisions']==8
    p=out/'arms'/f.ORDER[1]/'step-0002/state.pt';p.write_bytes(p.read_bytes()[:-1]);
    with pytest.raises(ValueError):f.queue(a,s,g)
