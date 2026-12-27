"""Synthetic tests for lexical sharing and paired recovery; flow assertions adapted from PR58."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import torch,numpy as np,pytest,math
import lb as f
import lb_eval as e
import basis as b
from lb import c,ne,st,encoded,sha256,digest,read
from test_engine import check_same

def test_normalization():
    g=torch.Generator().manual_seed(7);x=torch.randn((180,16),generator=g);y=x.clone();z=b.normalize(x);assert not z[:104].count_nonzero() and torch.equal(x,y);torch.testing.assert_close(z[104:].norm(dim=1),torch.ones(76))
    with pytest.raises(ValueError):b.normalize(torch.ones_like(x))

def test_rotation():
    words=['x']*104+['abc','cd','##de','##gg','last','quiet'];counts=[0]*104+[3,2,3,2,1,0];p,n=b.rotation(words,counts);assert p==list(range(104))+[105,104,107,106,108,109] and n==4

def test_centred_at_zero():
    x=torch.nn.Embedding(150,8,padding_idx=0);z=b.normalize(torch.randn(150,11));lookup=b.Additive(x,z);t=torch.tensor([[0,101,114,149,102]]);assert torch.equal(lookup(t),x(t)) and set(lookup.state_dict())=={'weight','delta'};assert not z.requires_grad

def test_gradient_sharing():
    x=torch.nn.Embedding(150,3,padding_idx=0);z=torch.zeros(150,2);z[105]=torch.tensor([1.,0.]);z[106]=torch.tensor([.5,.5]);z[107]=torch.tensor([0.,1.]);m=b.Additive(x,z);t=torch.tensor([105,106,107,0]);orig=m(t).detach().clone();m(t[:1]).sum().backward();assert torch.equal(m.delta.grad,torch.tensor([[1.,1.,1.],[0.,0.,0.]]))
    with torch.no_grad():m.delta.sub_(m.delta.grad*.1)
    d=m(t)-orig;torch.testing.assert_close(d[1],torch.full((3,),-.05));assert not d[2:].count_nonzero()

def test_weight_mutations():
    with pytest.raises(ValueError):b.Additive(torch.nn.Embedding(130,4),torch.zeros(131,5))
    with pytest.raises(ValueError):b.Additive(torch.nn.Embedding(130,4),torch.zeros(130,5,requires_grad=True))

def fixture(mp):
    arch=dict(vocab_size=180,lexical=8,width=16,layers=1,heads=2,max_len=12,dropout=.1);init=c.construct;mp.setattr(c,'construct',lambda seed:init(seed,arch));mp.setattr(f.shutil,'disk_usage',lambda *_:SimpleNamespace(free=2000000000))
    n=16;x=[[101,104+i,158,102] for i in range(n)];y=[i%2 for i in range(n)];lens=[4]*n;z=b.normalize(torch.randn(180,12,generator=torch.Generator().manual_seed(8)));r=z.clone();r[104:]=r[104:].flip(0);views=dict(aligned=z,rotated=r);fit=dict(x=x,y=y,lens=lens,ids=list(range(n)),views=views)
    sp=dict(arch=arch,parameters=sum(v.numel() for v in c.Student(**arch).parameters()),scope='fixture',parent={'marker':'old'},initial={},train_start={},plans={},controls={},sample=dict(methods={'matched_block':dict(n=n,ordered_hash=c.arrayhash(fit['ids']))},lengths_digest=c.arrayhash(lens),labels_digest=c.arrayhash(y)),basis=dict(basis_digests={k:c.tensorhash(v) for k,v in views.items()}),spare=1000000000,transfers=57000000,incidentals=12000000,state_cap=13500000)
    for seed in f.SEEDS:
        key=str(seed);m,opt=c.construct(seed);sp['initial'][key]=c.weights(m.state_dict());tr=[];prefix=[];plan=sp['plans'][key]=dict(epoch_digests=[],per_epoch=1,steps=4,checkpoints=[2,4])
        for ep in range(4):
            batches=c.batches(lens,0,seed,ep);plan['epoch_digests'].append(digest(batches));batch=batches[0];c.epoch_seed(0,seed,ep);z0,_=c.step(m,opt,[x[i] for i in batch],[y[i] for i in batch],ep,4);tr.append(z0)
            if ep in (1,3):prefix.append(dict(step=ep+1,trace=digest(tr),rng=c.tensorhash(torch.get_rng_state())))
        sp['controls'][key]=dict(name=f.oldname(seed),model=c.weights(m.state_dict()),prefixes=prefix,cache='fake');sp['train_start'][key]=c.weights(b.start(seed,z)[0].state_dict())
    return sp,fit,([20,22,27,32],([[101,150+i,102] for i in range(4)],[1,0,0,1]))

def test_fold(monkeypatch):
    s,fit,_=fixture(monkeypatch);m,opt=f.start(f.ORDER[0],s,fit);w,proof=b.fold(m);assert proof['folded']==s['initial']['601'] and not proof['update_l2'];c.step(m,opt,fit['x'],fit['y'],0,4);w,desc=b.fold(m);plain=c.Student(**s['arch']);plain.load_state_dict(w,strict=True);m.eval();plain.eval();ids,mask=c.batchize(fit['x'])
    with torch.no_grad():torch.testing.assert_close(m(ids,mask),plain(ids,mask),atol=1e-5,rtol=1e-5)
    assert desc['update_l2']>0 and b.SIDE not in w;assert torch.equal(w[b.LEFT][:104],m.tokens[0].weight[:104]);assert desc['parameters']==s['parameters']

def test_special_corruption(monkeypatch):
    s,fit,_=fixture(monkeypatch);m,opt=f.start(f.ORDER[0],s,fit);m.tokens[0].basis[0,0]=1.
    with pytest.raises(ValueError):b.fold(m)

def test_restore_exact(tmp_path,monkeypatch):
    s,fit,_=fixture(monkeypatch);a,tmp=tmp_path/'base',tmp_path/'continued';name=f.ORDER[0];f.train(a,name,'x',s,fit);f.train(tmp,name,'x',s,fit,1);torch.rand(20);f.train(tmp,name,'x',s,fit);get=lambda d:torch.load(d/'step-0004/state.pt',map_location='cpu',weights_only=True)
    check_same(get(a),get(tmp));proof=f.inspect(tmp,name,'x',s,fit);model=f.plain_model(s,fit,name,tmp,proof);assert c.weights(model.state_dict())==proof['merge']['folded']
    with pytest.raises(ValueError):f.train(tmp,name,'x',s,fit)

@pytest.mark.parametrize('case',['basis','initial','train_start','slot','labels','prefix','schedule'])
def test_changed(case,tmp_path,monkeypatch):
    s,fit,_=fixture(monkeypatch)
    if case=='basis':fit['views']['aligned'][104,0]+=.05
    if case in ('initial','train_start'):s[case]['601']='bad'
    if case=='slot':fit['ids'].reverse()
    if case=='labels':fit['y'][0]=1
    if case=='prefix':s['controls']['601']['prefixes'][0]['trace']='bad'
    if case=='schedule':s['plans']['601']['epoch_digests'][0]='bad'
    with pytest.raises(ValueError):f.train(tmp_path,f.ORDER[0],'x',s,fit)
    assert not list(tmp_path.glob('step-*'))

def test_storage(tmp_path,monkeypatch):
    s,fit,_=fixture(monkeypatch);assert f.prior.admission(tmp_path,s)[1]==1177000000;monkeypatch.setattr(f.shutil,'disk_usage',lambda *_:SimpleNamespace(free=1176999999))
    with pytest.raises(ValueError):f.prior.admission(tmp_path,s)

def test_pilot_limits():
    q=read(f.HERE/'timing.json');f.budget(q);q['checkpoint_projection']=13500001
    with pytest.raises(ValueError):f.budget(q)

def test_gate():
    a={k:dict(seeds={'601':dict(fixed=23,lost=0),'607':dict(fixed=24,lost=0)},fixed=47,lost=0,n=2350,ce_change=-.01) for k in ('aligned_minus_rotated','aligned_minus_uniform')};assert all(e.gate(a).values());v=a['aligned_minus_rotated'];v['fixed']=46;assert not e.gate(a)['net_both'];v['seeds']['601']['fixed']=0;assert not e.gate(a)['strict_both_starts'];v['ce_change']=0;assert not e.gate(a)['log_loss_both']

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
        r=ne.make_record(torch.tensor([[1.,0.],[0.,1.],[1.,0.],[1.,0.]]),z[1][1],t['model'],t['name'],'old',z[0]);p=controls/(t['name']+'.json');p.write_bytes(encoded(r));t['cache']=sha256(p)
    a=SimpleNamespace(cache=tmp_path/'cache',previous=tmp_path/'prior',out=out,teacher=tmp_path/'source'/'model',vocab=tmp_path/'source'/'vocab',stage='lock',limit=1,controls=controls,freeze=None);monkeypatch.setattr(f,'prepare',lambda a:(s,g,z));f.execute(a);a.pin=sha256(out/'protocol.json');a.package=tmp_path/'package.zip'
    with ZipFile(a.package,'x') as zipfile:
        zipfile.writestr('protocol.json',encoded(s))
        for k in f.CODE:zipfile.writestr('lexical-basis/'+k,(f.HERE/k).read_bytes())
    a.stage='fit';a.package_sha='bad'
    with pytest.raises(ValueError):f.execute(a)
    a.package_sha=sha256(a.package);f.execute(a);a.stage='freeze'
    with pytest.raises(ValueError):f.execute(a)
    with pytest.raises(ValueError):e.evaluate(a)
    a.stage='fit';a.limit=4;f.execute(a);assert len(list(out.glob('arms/*/step-*/state.pt')))==8
    with pytest.raises(ValueError):f.execute(a)
    a.stage='freeze';f.execute(a);a.freeze=sha256(out/'freeze.json');calls=[];predict=ne.predict
    def observe(m,x,ix):assert isinstance(m,c.Student) and b.SIDE not in m.state_dict();calls.append(ix);return predict(m,x,ix)
    monkeypatch.setattr(ne,'predict',observe);a.stage='score';e.evaluate(a);assert len(calls)==4
    with pytest.raises(ValueError):e.evaluate(a)
    a.stage='audit';a.receipt=sha256(out/'scores/receipt.json');e.evaluate(a);assert len(calls)==4 and read(out/'scores/audit.json')['cached_decisions']==8
    p=out/'arms'/f.ORDER[1]/'step-0002/state.pt';p.write_bytes(p.read_bytes()[:-1]);
    with pytest.raises(ValueError):f.queue(a,s,g)
