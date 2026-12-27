"""Synthetic tests only. Never touches the real teacher, private cache or any evaluation row."""
from pathlib import Path
from types import SimpleNamespace
import math,copy
import numpy as np
import torch,pytest
from scipy import sparse
from safetensors.torch import save_file
from frozen_cache import read,encoded,sha256,digest
import directions as g
import paired_transport as p
import transport_study as st


def fixture():
    gen=np.random.default_rng(76);mat=gen.normal(scale=.08,size=(160,12)).astype('f4');rows=gen.normal(size=(42,160));rows[:,:104]=0.;b=sparse.csr_matrix(rows)
    y=np.where(np.arange(42)%3,1.,-1.);return mat,b,y


def test_svd_and_direction():
    w,d,y=fixture();b,x,k=g.direction(w,d,y);bb,xx,kk=g.direction(w,d,y,True);np.testing.assert_allclose(bb,b,atol=1e-10);np.testing.assert_allclose(xx,x,atol=1e-10);assert k==kk
    t=x+.01;u,m=g.move(w,b,x,t);assert m['rows_changed']==len(w)-104 and np.array_equal(w[:104],u[:104]);assert g.cross_check(w,u,bb,t,xx)<1e-6
    delta=u[104:].astype(float)-w[104:];np.testing.assert_allclose(delta@b,np.full(len(delta),.005),atol=1e-7)
    np.testing.assert_allclose(delta-(delta@b)[:,None]*b[None,:]/(b@b),0,atol=1e-7)

def test_identity_and_fixed_center():
    w,d,y=fixture();b,x,k=g.direction(w,d,y);assert np.array_equal(g.move(w,b,x,x)[0],w);assert np.array_equal(g.move(w,b,x,-x,0.)[0],w)
    bb,xx,_=g.direction(w.astype('f8')+3,d,y);np.testing.assert_allclose(x,xx,atol=1.e-8)

@pytest.mark.parametrize('bad',['nan','length','large','zero','alpha','labels'])
def test_invalid(bad):
    w,d,y=fixture();b,x,k=g.direction(w,d,y);t=x.copy();alpha=.5
    if bad=='nan':t[149]=math.nan
    if bad=='length':t=t[:-1]
    if bad=='large':t+=1000
    if bad=='zero':b[:]=0.
    if bad=='alpha':alpha=1.4
    with pytest.raises(ValueError):
        if bad=='labels':g.direction(w,d,np.ones(len(y)))
        else:g.move(w,b,x,t,alpha)

def test_svd_catches_damage():
    w,d,y=fixture();b,x,k=g.direction(w,d,y);out,_=g.move(w,b,x,x);out[-1,0]+=.01
    with pytest.raises(ValueError,match='SVD'):g.cross_check(w,out,b,x,x)

def test_tensor_guards():
    a=torch.randn(150,8);b=a.clone();b[108:]+=.005;s={st.KEY:a,'other':torch.zeros(2)};t={st.KEY:b,'other':torch.zeros(2)};st.verify_tensors(s,t,b.numpy());t['other'][1]=1
    with pytest.raises(ValueError,match='non-lexical'):st.verify_tensors(s,t,b.numpy())
    t['other'].zero_();b[102]+=4
    with pytest.raises(ValueError,match='embedding'):st.verify_tensors(s,t,b.numpy())

def mock():
    g=torch.Generator().manual_seed(41);n=37;y=torch.randint(0,2,(n,),generator=g).tolist();keys=[str(i) for i in range(n)];x={}
    for k in p.ALL:
        z=torch.randn(n,2,generator=g);x[k]=st.ev.cache_record(k,'model',z,y,'marker')
        if k not in p.NEW:del x[k]['logits']
    return keys,y,x

def test_exact_and_audited():
    keys,y,x=mock();r=p.effects(keys,y,x,237);a=p.arithmetic(keys,y,x,r,237);assert a['checked']==12*len(y) and a['new']==8*len(y) and sum(a['patterns']['full_minus_base'].values())==len(y)
    order=np.random.default_rng(1).permutation(len(y));q=copy.deepcopy(x)
    for e in q.values():e['predictions']=[e['predictions'][i] for i in order]
    assert r==p.effects([keys[i] for i in order],[y[i] for i in order],q,237)

def test_treatment_direction_and_zero_secondary():
    rows={k:dict(n=3,predictions=[0,0,int(k.endswith('full'))],correct=2+int(k.endswith('full')),cross_entropy=.3) for k in p.ALL}
    v=p.effects(['a','b','c'],[0,0,1],rows,7)['contrasts'];assert v['full_minus_base']['mean']==v['full_minus_leading']['mean']==1/3;assert v['leading_minus_base']['mean']==0

@pytest.mark.parametrize('bad',['interval','argmax','bool','loss','pair','metric','groups'])
def test_reject_damage(bad):
    keys,y,x=mock();r=p.effects(keys,y,x,113);i=x[p.NEW[0]];q=r['contrasts']['full_minus_base']
    if bad=='interval':q['interval'][1]+=.01
    if bad=='argmax':i['logits'][0]=i['logits'][0][::-1]
    if bad=='bool':i['predictions'][2]=True
    if bad=='loss':i['cross_entropy']+=.01;r['endpoints'][p.NEW[0]]['cross_entropy']=i['cross_entropy']
    if bad=='pair':q['pairs'][0]['fixed']+=1
    if bad=='metric':q['mean']+=1
    if bad=='groups':keys[0]=keys[1]
    with pytest.raises(ValueError):p.arithmetic(keys,y,x,r,113)

def test_no_premature_score(tmp_path,monkeypatch):
    a=SimpleNamespace(out=tmp_path,stage='score',freeze=None);monkeypatch.setattr(st.ev,'inputs',lambda *args:pytest.fail('early data'))
    with pytest.raises(ValueError,match='freeze'):st.evaluate(a,{})
    a.freeze='bad';(tmp_path/'freeze.json').write_text('{}')
    with pytest.raises(ValueError,match='pin'):st.evaluate(a,{})

def test_no_duplicate_build(tmp_path):
    (tmp_path/'arms').mkdir()
    with pytest.raises(ValueError,match='repeated'):st.fit(SimpleNamespace(out=tmp_path),{})

def test_synthetic_joint_score_once(tmp_path,monkeypatch):
    gen=torch.Generator().manual_seed(9);arch=dict(vocab_size=160,width=8,layers=1,heads=2,max_len=6,dropout=.1)
    a=SimpleNamespace(out=tmp_path,parent=tmp_path/'controls',teacher=None,cache=None,pin='link',sst=None,tokenizer=None,stage='score');spec=dict(prior={},fit_cap_s=360)
    monkeypatch.setattr(st,'ARCH',arch);raw=torch.randn(160,8,generator=gen)*.2
    for b in p.BASES:
        model=st.ev.WordPieceTransformer(**arch);model.tokens.weight.data.copy_(raw+.001*torch.randn(160,8,generator=gen));f=st.prior_path(a,b);f.parent.mkdir(parents=True);save_file(model.state_dict(),str(f));spec['prior'][b]={'model':sha256(f)}
    x=fixture()[1];y=fixture()[2];monkeypatch.setattr(g,'root_design',lambda *_:(x,y));monkeypatch.setattr(g,'teacher_views',lambda *_:dict(leading=raw.numpy(),full=(raw+.001*torch.randn(160,8,generator=gen)).numpy()))
    monkeypatch.setattr(st.shutil,'disk_usage',lambda *_:SimpleNamespace(free=5_000_000_000));st.fit(a,spec);a.freeze=sha256(a.out/'freeze.json');assert len(st.frozen(a,spec)['models'])==8
    seq=[[101,104+i%42,102] for i in range(872)];y=[j%2 for j in range(872)];keys=[str(i) for i in range(872)]
    monkeypatch.setattr(st,'TOK',digest(seq));monkeypatch.setattr(st.ev,'inputs',lambda *_:(seq,keys,y));calls=[]
    def score(model,z):calls.append(1);return torch.randn(len(y),2,generator=gen)
    monkeypatch.setattr(st.ev,'predict',score);monkeypatch.setattr(st,'controls',lambda *_:{b+'-base':dict(n=872,predictions=[0]*872,correct=436,cross_entropy=.8) for b in p.BASES})
    st.evaluate(a,spec);assert len(calls)==8
    with pytest.raises(ValueError,match='repeated score'):st.evaluate(a,spec)
    a.receipt=sha256(tmp_path/'dev'/'receipt.json');a.stage='audit';st.evaluate(a,spec);assert len(calls)==8 and read(tmp_path/'dev'/'audit.json')['checked']==10464
    with pytest.raises(ValueError,match='receipt required'):st.evaluate(a,spec)
    path=tmp_path/'arms'/(p.NEW[-1]+'.safetensors');path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError,match='pin'):st.frozen(a,spec)
