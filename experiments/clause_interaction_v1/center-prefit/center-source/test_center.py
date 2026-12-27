"""Synthetic unit and pipeline tests. No real input, existing study weight or neural evaluation needed."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import copy
import torch,numpy as np,pytest
from safetensors.torch import save_file
import center_metrics as p
import center_math as m
import center_study as d
from frozen_cache import sha256,digest,encoded,read


def toy():
    g=torch.Generator().manual_seed(7103);parent={'tokens.weight':torch.randn(8,4,generator=g),'a':torch.randn(9,7,generator=g),'b':torch.randn(5,generator=g)}
    def add():return {k:v.clone() if k==m.TOKEN else v+.08*torch.randn(v.shape,generator=g) for k,v in parent.items()}
    t,n=add(),add();s=sum(float((t[k].double()-n[k].double()).square().sum()) for k in parent);return parent,t,n,s


def test_fixed_geometry():
    a,b,c,e=toy();before=copy.deepcopy([a,b,c]);l,r=m.construct(a,b,c);z=m.independent(a,b,c,l,r,e)
    assert z['coordinates']==68 and z['token_coordinates']==32 and z['contrast_max_error']<1e-6
    for i,j in zip(before,[a,b,c]):assert all(torch.equal(i[k],j[k]) for k in i)
    for k in a:torch.testing.assert_close(l[k].double()+r[k],2*a[k].double(),rtol=0,atol=1e-6)

def test_swapping_inputs_swaps_signs():
    a,b,c,_=toy();x,y=m.construct(a,b,c);v,u=m.construct(a,c,b);assert all(torch.equal(x[k],u[k]) and torch.equal(y[k],v[k]) for k in a)

@pytest.mark.parametrize('fault',['token','dtype','nonfinite','missing','shape'])
def test_bad_input(fault):
    a,b,c,_=toy()
    if fault=='token':c[m.TOKEN][0,0]+=1
    if fault=='dtype':b['a']=b['a'].double()
    if fault=='nonfinite':b['b'][2]=torch.inf
    if fault=='missing':del b['b']
    if fault=='shape':c['a']=c['a'][:2]
    with pytest.raises(ValueError):m.construct(a,b,c)

def test_wrong_scale_and_damaged_pair():
    a,b,c,e=toy();x,y=m.construct(a,b,c)
    with pytest.raises(ValueError,match='norms'):m.independent(a,b,c,x,y,4*e)
    x['a'][3,3]+=.01
    with pytest.raises(ValueError,match='reconstruction'):m.independent(a,b,c,x,y,e)

def test_zero_change_not_accepted():
    a,b,c,e=toy();x,y=m.construct(a,b,b)
    with pytest.raises(ValueError):m.independent(a,b,b,x,y,e)

def rows():
    g=torch.Generator().manual_seed(445);n=67;keys=[str(k) for k in range(n)];y=[i%2 for i in range(n)]
    z={k:d.ev.cache_record(k,'ep',torch.randn(n,2,generator=g),y,'marker') for k in p.ALL};del z['parent']['logits']
    diag={k:{'contrast':{'mean_abs_difference':.3}} for k in p.ALL};return keys,y,z,diag

def test_independent_and_order():
    keys,y,z,g=rows();v=p.scores(keys,y,z,g,372);q=p.audit(keys,y,z,v,372);assert q['checked']==9*67 and q['reused']==5*67
    for r in z.values():r['predictions'].reverse()
    assert p.scores(keys[::-1],y[::-1],z,g,372)==v

def test_primary_is_parent_not_null():
    keys,y,z,g=rows()
    for k,t in z.items():
        positive=k=='parent' or k.endswith('minus');t.update(correct=len(y) if positive else 0,predictions=y if positive else [1-i for i in y])
    r=p.scores(keys,y,z,g,7);assert r['primary']=='plus_minus_parent' and r['contrasts'][r['primary']]['mean']==-1 and not r['decision']['continue_direction']

@pytest.mark.parametrize('kind',['draws','change','integer','logit','ce','gate','row','entry'])
def test_tampering(kind):
    keys,y,z,g=rows();rep=p.scores(keys,y,z,g,101);q=z[p.NEW[0]];cmp=rep['contrasts']['plus_minus_parent']
    if kind=='draws':cmp['interval'][0]+=.01
    if kind=='change':cmp['pairs'][0]['fixed']+=1
    if kind=='integer':z['parent']['predictions'][0]=True
    if kind=='logit':q['logits'][3].reverse()
    if kind=='ce':q['cross_entropy']+=.03;rep['endpoints'][p.NEW[0]]['cross_entropy']=q['cross_entropy']
    if kind=='gate':rep['decision']['continue_direction']=not rep['decision']['continue_direction']
    if kind=='row':keys[2]=keys[1]
    if kind=='entry':del z[p.OLD[-1]]
    with pytest.raises(ValueError):p.audit(keys,y,z,rep,101)

def test_improvement_requires_both_shuffles():
    c=dict(pairs=[dict(delta=.01),dict(delta=.03)],mean_ce_change=0.0);g={k:dict(contrast={'mean_abs_difference':float(k=='parent')}) for k in p.ALL}
    assert p.decision(c,g)['continue_direction'];c['pairs'][1]['delta']=0.;assert not p.decision(c,g)['continue_direction']

def test_no_marker_no_score(tmp_path,monkeypatch):
    a=SimpleNamespace(out=tmp_path,freeze=None,stage='score');monkeypatch.setattr(d.ev,'inputs',lambda *_:pytest.fail('early split'))
    with pytest.raises(ValueError,match='freeze'):d.evaluate(a,{})
    assert not list(tmp_path.iterdir())

def test_no_overwrite(tmp_path):
    (tmp_path/'arms').mkdir();a=SimpleNamespace(out=tmp_path)
    with pytest.raises(ValueError,match='repeat'):d.build(a,{})

def test_stale_archive(tmp_path):
    f=tmp_path/'protocol.json';f.write_bytes(encoded({'key':'data'}));z=tmp_path/'old.zip'
    with ZipFile(z,'x') as q:q.writestr('protocol.json',encoded({}))
    a=SimpleNamespace(out=tmp_path,archive=z,archive_sha=sha256(z),pin=sha256(f))
    with pytest.raises(ValueError,match='archive'):d.package(a,{'key':'data'})

def test_only_new_inference(tmp_path,monkeypatch):
    a=SimpleNamespace(out=tmp_path,stage='score',pin='toy',teacher=None,sst=None);d0=tmp_path/'arms';d0.mkdir();torch.manual_seed(123);arch=dict(vocab_size=190,width=8,layers=1,heads=2,max_len=12,dropout=.1);models={}
    for k in p.NEW:
        f=d0/(k+'.safetensors');save_file(d.ev.WordPieceTransformer(**arch).state_dict(),str(f));models[k]=sha256(f)
    path=tmp_path/'freeze.json';path.write_bytes(encoded(dict(protocol=a.pin,models=models,original_test_opened=False,wall_s=1.)));a.freeze=sha256(path)
    seq=[[101,107+i%30,102] for i in range(872)];keys=[str(i) for i in range(872)];gold=[i%2 for i in range(872)];spec=dict(rows=d.ev.ROWS,ordered_inputs=digest(seq),arch=arch,build_cap_s=120,score_cap_s=180,reserved_digest='test',nominee='test',scope='toy')
    old={k:d.ev.cache_record(k,'ep',torch.randn(872,2),gold,'marker') for k in (*p.OLD,'parent')};del old['parent']['logits'];gen=np.random.default_rng(609);syn={k:gen.normal(size=(284,4,2)).astype('f4') for k in (*old,'teacher')}
    calls=[];hold=[];monkeypatch.setattr(d,'prior_entries',lambda *_:(copy.deepcopy(old),copy.deepcopy(syn)));monkeypatch.setattr(d,'reserve',lambda *_:[[101,104,102]]*1136);monkeypatch.setattr(d.ev,'inputs',lambda *_:(seq,keys,gold))
    def predict(m,v):calls.append(1);return torch.randn(len(v),2)
    def probe(v,m,tag,stop):hold.append(tag);return gen.normal(size=(284,4,2)).astype('f4')
    monkeypatch.setattr(d.ev,'predict',predict);monkeypatch.setattr(d.cr,'infer',probe);d.evaluate(a,spec);assert len(calls)==4 and hold==['student']*4
    with pytest.raises(ValueError,match='repeat'):d.evaluate(a,spec)
    a.stage='audit';a.receipt=sha256(tmp_path/'dev/receipt.json');d.evaluate(a,spec);assert read(tmp_path/'dev/audit.json')['checked']==7848 and len(calls)==len(hold)==4
    with pytest.raises(ValueError):d.evaluate(a,spec)
    altered=d0/(p.NEW[0]+'.safetensors');altered.write_bytes(altered.read_bytes()[:-1]);
    with pytest.raises(ValueError):d.frozen(a,spec)
