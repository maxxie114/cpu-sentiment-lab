"""Artificial data only. Tests exercise the new four-fold code, including all 24 mock students."""
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZipFile
import torch,numpy as np,pytest
import rep_eval as ev
import replicate as r
from replicate import c,cc,tr,st,ne,digest,read,sha256,encoded,ORDER,FOLDS,SEEDS,MODES

def fixture(mp):
    arch=dict(vocab_size=180,lexical=8,width=16,layers=1,heads=2,max_len=12,dropout=.1);orig=c.construct;mp.setattr(c,'construct',lambda seed:orig(seed,arch));mp.setattr(r.shutil,'disk_usage',lambda *_:SimpleNamespace(free=2000000000))
    s=dict(arch=arch,scope='synthetic',initial={str(t):c.weights(c.construct(t)[0].state_dict()) for t in SEEDS},folds={},order=list(ORDER),spare=1000000000,transfers=13500000,incidentals=32000000,state_cap=13500000,queries=16);fits={};held={}
    for k in FOLDS:
        gen=np.random.default_rng(1000+k);n=150;rows=[tuple(gen.integers(104,132,size=6).tolist()) for _ in range(n)];inner,parts=cc.split(rows);y=gen.integers(0,2,size=n).tolist();roles=[i%5==0 for i in range(n)];order,rot=cc.rotate(rows,roles,y,inner);lens=[8]*n;x=[[101,*t,102] for t in rows];ids=list(range(n));fit=fits[k]=dict(x=x,y=y,ids=ids,inner=inner,roles=roles,order=order,lens=lens)
        q=[k*1000+i for i in range(4)];held[k]=(q,([[101,160+i,102] for i in range(4)],[0,1,1,0]));s['folds'][str(k)]=dict(fit=n,ordered_hash=cc.digest(ids),lengths_digest=cc.digest(lens),labels_digest=cc.digest(y),token_commitment=digest(rows),inner=parts,rotation=rot,schedules={str(seed):dict(updates=4,per_epoch=1,passes=[digest(c.batches(lens,k,seed,e)) for e in range(4)]) for seed in SEEDS})
    return s,fits,held

def sample():
    gen=torch.Generator().manual_seed(782);held={};data={}
    for k in FOLDS:
        y=[0,1,0,1]*k;ix=list(range(k*100,k*100+len(y)));held[k]=(ix,(None,y))
        for seed in SEEDS:
            for m in MODES:
                key=f'{k}-{seed}-{m}';data[key]=r.ne.make_record(torch.randn(len(y),2,generator=gen),y,'m',key,'p',ix)
    return data,held

def test_no_pilot():
    assert len(set(ORDER))==24 and all(1<=r.split(n)[0]<=4 for n in ORDER)
    with pytest.raises(ValueError):r.split('0-601-aligned')

def test_drops():
    old={'fold':1,'query_count':5,'methods':{'matched_block':dict(n=9,exposed_phrases_left=2,fit_hash='a')}};ref={'n_query':5,'methods':{'purged':dict(n_fit=7,fit_hash='b')}};v=dict(fold=1,queries=5,fit=7,extra_drops=2,fit_hash='b');r.eligibility(ref,old,v,1);v['fit_hash']='a'
    with pytest.raises(ValueError):r.eligibility(ref,old,v,1)

def test_budget(tmp_path,monkeypatch):
    s=dict(order=list(ORDER),spare=1000000000,transfers=13500000,incidentals=32000000,state_cap=13500000);monkeypatch.setattr(r.shutil,'disk_usage',lambda *_:SimpleNamespace(free=1369500000));assert r.admission(tmp_path,s)[1]==1369500000;monkeypatch.setattr(r.shutil,'disk_usage',lambda *_:SimpleNamespace(free=1369499999))
    with pytest.raises(ValueError):r.admission(tmp_path,s)

def test_timing(tmp_path):
    (tmp_path/'0000.open').write_bytes(encoded(dict(binding='b',prior=0.,maximum=90.)));assert st.clock(tmp_path,'b')==(90.,1)
    with pytest.raises(ValueError):st.clock(tmp_path,'bad')

def test_untouched_inner_query(tmp_path,monkeypatch):
    s,f,h=fixture(monkeypatch);fit=f[2];v=s['folds']['2'];t0,_=tr.inner_scores(tmp_path/'a',fit,r.adapt(v),'b',True);x=fit['inner']==0;y=np.array(fit['y']);y[x]=1-y[x];fit['y']=y.tolist();v['labels_digest']=cc.digest(fit['y']);w=[tuple(q[1:-1]) for q in fit['x']];fit['order'],v['rotation']=cc.rotate(w,fit['roles'],fit['y'],fit['inner']);t1,_=tr.inner_scores(tmp_path/'b',fit,r.adapt(v),'b',True);assert np.array_equal(t0['aligned'][x],t1['aligned'][x])

def test_plain_free(monkeypatch,tmp_path):
    s,f,h=fixture(monkeypatch);g=f[1];a=SimpleNamespace(pin='x',targets='y');name='1-601-uniform';r.train(tmp_path/'arm',name,a,s,g,None);v,_=r.inspect(tmp_path/'arm',name,a,s,g);assert v['done']['steps']==4 and 'targets' not in g

def test_ordinary_exact(monkeypatch,tmp_path):
    s,f,h=fixture(monkeypatch);g=f[3];a=SimpleNamespace(pin='x',targets='y');name='3-607-uniform';r.train(tmp_path/'arm',name,a,s,g,None);v,_=r.inspect(tmp_path/'arm',name,a,s,g);m,o=c.construct(607)
    for j in range(4):
        b=c.batches(g['lens'],3,607,j)[0];c.epoch_seed(3,607,j);c.step(m,o,[g['x'][i] for i in b],[g['y'][i] for i in b],j,4)
    assert v['done']['model']==c.weights(m.state_dict())

@pytest.mark.parametrize('case',['seed','labels','tokens','order','schedule','teacher','stream','partial'])
def test_no_drift(case,monkeypatch,tmp_path):
    s,f,h=fixture(monkeypatch);g=f[1];v=s['folds']['1'];a=SimpleNamespace(pin='x',targets='y');d=tmp_path/'arm';g['targets'],g['seal']=tr.paired(g,np.linspace(.05,.95,len(g['x'])));ref=None
    if case=='seed':s['initial']['601']='bad'
    if case=='labels':g['y'][0]=1-g['y'][0]
    if case=='tokens':g['x'][0][2]+=1
    if case=='order':g['ids'].reverse()
    if case=='schedule':v['schedules']['601']['passes'][0]='bad'
    if case=='teacher':g['targets']['aligned'][0]=.8
    if case=='stream':ref=['bad']*4
    if case=='partial':d.mkdir()
    with pytest.raises(ValueError):r.train(d,ORDER[0],a,s,g,ref)
    assert not (d/'done.json').exists()

def test_gate():
    g={k:dict(n=9744,fixed=100,lost=2,difference=.01,ce_change=0.,seeds={str(s):dict(fixed=50,lost=1) for s in SEEDS}) for k in ev.KEYS};fs={i:dict(contrasts={k:dict(difference=.01) for k in ev.KEYS}) for i in FOLDS};assert all(ev.gate(g,fs).values());g[ev.KEYS[0]]['fixed']=99;assert not ev.gate(g,fs)['both_net'];g[ev.KEYS[1]]['seeds']['607']['lost']=50;assert not ev.gate(g,fs)['both_starts'];g[ev.KEYS[0]]['ce_change']=1.e-4;assert not ev.gate(g,fs)['both_loss'];fs[1]['contrasts'][ev.KEYS[0]]['difference']=0;assert ev.gate(g,fs)['fold_consistency'];fs[2]['contrasts'][ev.KEYS[0]]['difference']=0;assert not ev.gate(g,fs)['fold_consistency']

def test_stratified():
    d=[np.full((k,3),-2 if k==1 else 2) for k in FOLDS];assert ev.bootstrap(d,246)==[[.8,.8]]*3

def test_audit():
    data,held=sample();q=ev.compute(data,held,221);proof=ev.audit(data,held,q,221);assert proof['decisions']==240 and proof['roots']==40

@pytest.mark.parametrize('fault',['prediction','integer','score','repeat','missing','interval','gate','pilot','start','loss'])
def test_panel(fault):
    d,h=sample();q=ev.compute(d,h,123);z=d[ORDER[0]]
    if fault=='prediction':z['logits'][1].reverse()
    if fault=='integer':z['predictions'][0]=True
    if fault=='score':q['pooled']['methods']['uniform']['correct']+=1
    if fault=='repeat':h[4][0][0]=h[2][0][0]
    if fault=='missing':del d[ORDER[-1]]
    if fault=='interval':q['pooled']['contrasts'][ev.KEYS[0]]['interval'][0]+=.05
    if fault=='gate':q['replicated']=not q['replicated']
    if fault=='pilot':q['pilot_included']=True
    if fault=='start':q['folds']['3']['contrasts'][ev.KEYS[2]]['seeds']['607']['lost']+=1
    if fault=='loss':q['pooled']['methods']['rotated']['ce']+=.001
    with pytest.raises(ValueError):ev.audit(d,h,q,123)

def test_all_endpoints(tmp_path,monkeypatch):
    s,f,held=fixture(monkeypatch);out=tmp_path/'study';a=SimpleNamespace(cache=tmp_path/'cache',pilot=tmp_path/'p'/'lock',student=tmp_path/'s'/'lock',lexical=tmp_path/'l'/'lock',out=out,stage='lock',freeze=None,limit=2);monkeypatch.setattr(r,'prepare',lambda _: (s,f,held));r.execute(a);a.pin=sha256(out/'protocol.json');a.package=tmp_path/'pre.zip'
    with ZipFile(a.package,'x') as z:
        z.writestr('protocol.json',encoded(s))
        for k in r.CODE:z.writestr('nr-code/'+k,(r.HERE/k).read_bytes())
    a.stage='targets';a.package_sha='bad'
    with pytest.raises(ValueError):r.execute(a)
    a.package_sha=sha256(a.package);r.execute(a);a.targets=sha256(out/'targets.json');assert len(list(out.glob('teachers/*/*/primary.npy')))==20
    with pytest.raises(ValueError):r.execute(a)
    monkeypatch.setattr(r.l,'fit',lambda *_:pytest.fail('teacher rerun'));a.stage='fit';r.execute(a);assert len(list(out.glob('arms/*/done.json')))==2;a.stage='freeze'
    with pytest.raises(ValueError):r.execute(a)
    with pytest.raises(ValueError):ev.evaluate(a)
    a.limit=24;a.stage='fit';r.execute(a);assert len(list(out.glob('arms/*/step-*/state.pt')))==24
    with pytest.raises(ValueError):r.execute(a)
    a.stage='freeze';r.execute(a);a.freeze=sha256(out/'freeze.json');a.stage='score';orig=ne.predict;calls=[]
    def single(m,x,ix):
        assert type(m)==c.Student;calls.append(1);return orig(m,x,ix)
    monkeypatch.setattr(ne,'predict',single);ev.evaluate(a);assert len(calls)==24
    with pytest.raises(ValueError):ev.evaluate(a)
    a.stage='audit';a.receipt=sha256(out/'scores/receipt.json');ev.evaluate(a);assert len(calls)==24 and read(out/'scores/audit.json')['decisions']==96
    path=out/'arms'/ORDER[0]/'step-0004/state.pt';path.write_bytes(path.read_bytes()[:-1]);
    with pytest.raises(ValueError):r.queue(a,s,f)
