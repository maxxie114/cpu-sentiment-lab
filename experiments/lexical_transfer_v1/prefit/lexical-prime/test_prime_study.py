"""End-to-end simulation with tiny artificial records and no real split or parent."""
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
import pytest
import torch
import prime_study as d
import prime_eval as v
import engine as en
from test_engine import toy,advance,check_same
from prime_engine import PrimeEngine
from frozen_cache import digest,sha256,read,encoded


def sample(monkeypatch):
    cfg,data,l,p=toy();cfg['arch']['layers']=3;monkeypatch.setattr(d,'LAYOUT',l);origin={}
    for seed in d.SEEDS:
        base=en.Engine(cfg,l,seed,'replay');advance(base,data,p,l.total);rng=en.tensor_hash(torch.get_rng_state())
        new=PrimeEngine(cfg,l,seed,base.start)
        origin[str(seed)]=dict(target=en.tensor_hash(data.types),tokens_start=en.tensor_hash(new.student.tokens.weight),plan=digest(p),shared=base.start,initial=new.start,final_rng=rng,
             trace={str(k):digest(base.trace[:k]) for k in l.boundaries})
    return cfg,data,l,p,origin


def test_clock_reserves_full_unfinished_interval(tmp_path):
    (tmp_path/'0000.open').write_bytes(encoded(dict(prior=0.,binding='toy',max_s=270.)))
    assert d.charged(tmp_path,'toy')==(270.,1)
    with pytest.raises(ValueError):d.charged(tmp_path,'different')
    (tmp_path/'0000.closed').write_bytes(encoded(dict(opening=sha256(tmp_path/'0000.open'),elapsed=271.)))
    with pytest.raises(ValueError,match='late'):d.charged(tmp_path,'toy')


def test_budget_insufficient_before_write(tmp_path,monkeypatch):
    monkeypatch.setattr(d,'CAP',2.)
    with pytest.raises(ValueError,match='budget'):
        with d.reserve(tmp_path,'toy'):pytest.fail('admitted')
    assert not list((tmp_path/'clock').iterdir())


def test_recovery_exact_and_done_guard(tmp_path,monkeypatch):
    cfg,data,l,p,origin=sample(monkeypatch);r=origin['509'];make=lambda:PrimeEngine(cfg,l,509,r['shared'])
    direct=make();advance(direct,data,p,l.total);target=direct.snapshot('toy')
    for k in l.boundaries:
        torch.randn(71);assert d.train(tmp_path,'toy',make,lambda:(data,p),r,1)==k
    check_same(target,torch.load(tmp_path/'step-0008'/'state.pt',weights_only=True))
    assert d.verify_final(tmp_path,'toy',make,r)['steps']==8
    with pytest.raises(ValueError,match='already complete'):d.train(tmp_path,'toy',make,lambda:(data,p),r,1)
    (tmp_path/'endpoint.safetensors').write_bytes((tmp_path/'endpoint.safetensors').read_bytes()[:-1]+b'X')
    with pytest.raises(ValueError):d.verify_final(tmp_path,'toy',make,r)


@pytest.mark.parametrize('fault',['origin','plan','trace'])
def test_block_drift(tmp_path,monkeypatch,fault):
    cfg,data,l,p,origin=sample(monkeypatch);r=origin['503'];make=lambda:PrimeEngine(cfg,l,503,r['shared'])
    if fault=='origin':r['initial']='bad'
    elif fault=='plan':r['plan']='bad'
    else:r['trace']['2']='bad'
    with pytest.raises(ValueError):d.train(tmp_path,'toy',make,lambda:(data,p),r,1)
    assert not list(tmp_path.glob('step-*'))


def test_toy_lock_queue_freeze(tmp_path,monkeypatch):
    cfg,data,l,p,origin=sample(monkeypatch);spec={'origin':origin};parent=tmp_path/'old';parent.mkdir()
    (parent/'freeze.json').write_text('{}');(parent/'protocol.json').write_bytes(encoded(dict(per_pass={str(s):[] for s in d.SEEDS})))
    audit=tmp_path/'audit.json';audit.write_text('{}')
    a=SimpleNamespace(run=parent,primary=tmp_path/'primary',primary_audit=audit,cache=tmp_path/'cache',
          config=tmp_path/'cfg'/'cfg.json',out=tmp_path/'new',stage='protocol',freeze_sha=d.PARENT,segments=4)
    monkeypatch.setattr(d,'controls',lambda arg:(spec,cfg));monkeypatch.setattr(d.study,'audit_cache',lambda *args:(data,cfg))
    monkeypatch.setattr(d.en,'plan',lambda *args:p)
    d.execute(a);a.protocol_sha=sha256(a.out/'protocol.json');a.package=tmp_path/'test.zip'
    with ZipFile(a.package,'w') as z:
        z.writestr('protocol.json',encoded(spec))
        for f in d.SOURCES:z.writestr('lexical-prime/'+f,(d.HERE/f).read_bytes())
    a.package_sha='bad';a.stage='freeze'
    with pytest.raises(ValueError,match='package hash'):d.execute(a)
    a.package_sha=sha256(a.package)
    with pytest.raises(ValueError,match='missing'):d.execute(a)
    a.stage='fit';a.seed=509
    with pytest.raises(ValueError,match='reordered'):d.execute(a)
    for s in d.SEEDS:
        a.seed=s;d.execute(a)
        with pytest.raises(ValueError,match='completed seed'):d.execute(a)
    assert not (a.out/'freeze.json').exists()
    a.stage='freeze';d.execute(a);assert set(read(a.out/'freeze.json')['arms'])==set(d.NAMES)
    with pytest.raises(ValueError,match='already frozen'):d.execute(a)


def test_no_parent_no_work(tmp_path):
    with pytest.raises(ValueError,match='missing audited'):d.execute(SimpleNamespace(run=tmp_path))
    assert not list(tmp_path.iterdir())


def test_evaluation_guards(tmp_path,monkeypatch):
    a=SimpleNamespace(out=tmp_path,evidence=tmp_path/'dev',prime_freeze_sha='no')
    monkeypatch.setattr(v.ev,'inputs',lambda *_:pytest.fail('premature inference'))
    with pytest.raises(ValueError):v.score(a)
    assert not a.evidence.exists()
    a.evidence.mkdir();(a.evidence/'interrupted').touch()
    with pytest.raises(ValueError,match='existing'):v.score(a)


def fake():
    rng=np.random.default_rng(253);y=rng.integers(2,size=53).tolist();keys=[str(i) for i in range(len(y))];records={}
    for name in sorted(v.ALL):
        z=torch.tensor(rng.normal(size=(len(y),2)),dtype=torch.float32)
        records[name]=v.ev.cache_record(name,'hash',z,y,'mark')
    return keys,y,records


def test_audit_agrees_and_detects_alterations():
    keys,y,records=fake();r=v.effects(keys,y,records,draws=453)
    assert v.recalculate(keys,y,records,r,draws=453)['predictions_verified']==318
    r['descriptive_percentile_95'][0]+=.01
    with pytest.raises(ValueError,match='draws'):v.recalculate(keys,y,records,r,draws=453)
    records['503-replay']['predictions'][0]=False
    with pytest.raises(ValueError):v.effects(keys,y,records,draws=2)
    with pytest.raises(ValueError,match='integer'):v.recalculate(keys,y,records,r,draws=453)


def test_pairs_signed_as_treatment_minus_control():
    x={k:dict(n=2,name=k,predictions=[1,int('prime' in k)],correct=1+int('prime' in k),cross_entropy=.5) for k in v.ALL}
    r=v.effects(['one','two'],[1,1],x,20);assert r['mean']==.5 and r['seed_sd']==0
    assert all(row['corrected']==1 and row['newly_wrong']==0 for row in r['by_seed'])
    with pytest.raises(ValueError,match='distinct'):v.effects(['a','a'],[1,1],x,1)
    x.pop('521-replay')
    with pytest.raises(ValueError,match='inventory'):v.effects(['a','b'],[1,1],x,1)


def test_scoring_caches_only_three_new_models(tmp_path,monkeypatch):
    from safetensors.torch import save_file
    primary=tmp_path/'old';primary.mkdir();out=tmp_path/'new';out.mkdir();run=tmp_path/'parent';run.mkdir();(out/'arms').mkdir()
    seq=[[101,105+i%20,102] for i in range(872)];gold=[i%2 for i in range(872)];keys=[str(i) for i in range(872)]
    cfg,_,_,_=toy();arch=dict(cfg['arch'],layers=3);orig={};old={};new={};cache={};summary={}
    (primary/'dev-opened.json').write_bytes(encoded({'tokens':digest(seq)}));marker=sha256(primary/'dev-opened.json')
    for seed,name,c in zip(d.SEEDS,d.NAMES,v.CONTROLS):
        f=out/'arms'/name;f.mkdir();model=v.ev.WordPieceTransformer(**arch);save_file(model.state_dict(),str(f/'endpoint.safetensors'))
        new[name]=dict(endpoint=sha256(f/'endpoint.safetensors'));orig[str(seed)]=dict(control='control'+str(seed));old[c]=dict(endpoint=orig[str(seed)]['control'])
        rec=v.ev.cache_record(c,old[c]['endpoint'],torch.ones(872,2),gold,marker)
        (primary/(c+'.json')).write_bytes(encoded(rec));cache[c]=sha256(primary/(c+'.json'))
        summary[c]=dict(n=872,correct=436,accuracy=.5,cross_entropy=rec['cross_entropy'])
    (primary/'receipt.json').write_bytes(encoded(dict(marker=marker,caches=cache)));(primary/'report.json').write_bytes(encoded(dict(endpoints=summary)))
    (run/'freeze.json').write_bytes(encoded(dict(arms=old)));audit=tmp_path/'parent-audit.json';audit.write_text('{}')
    for key,path in [('PARENT',run/'freeze.json'),('REPORT',primary/'report.json'),('RECEIPT',primary/'receipt.json'),('AUDIT',audit)]:monkeypatch.setattr(d,key,sha256(path))
    spec=dict(origin=orig,arch=arch);(out/'protocol.json').write_bytes(encoded(spec));pin=sha256(out/'protocol.json')
    fr=d.marker(pin,new);(out/'freeze.json').write_bytes(encoded(fr));calls=[]
    monkeypatch.setattr(d,'controls',lambda a:(spec,cfg));monkeypatch.setattr(d,'verify_package',lambda *args:None)
    monkeypatch.setattr(d,'run_queue',lambda *args:fr);monkeypatch.setattr(v.ev,'inputs',lambda *_:(seq,keys,gold))
    actual=v.ev.predict
    def predict(m,x):calls.append(1);return actual(m,x)
    monkeypatch.setattr(v.ev,'predict',predict)
    a=SimpleNamespace(run=run,primary=primary,primary_audit=audit,freeze_sha=d.PARENT,out=out,prime_freeze_sha=sha256(out/'freeze.json'),
                       protocol_sha=pin,stage='score',evidence=tmp_path/'evidence',sst=None,tokenizer=None)
    v.score(a);assert len(calls)==3
    with pytest.raises(ValueError,match='existing'):v.score(a)
    a.receipt_sha=sha256(a.evidence/'receipt.json');v.audit(a)
    assert len(calls)==3 and read(a.evidence/'audit.json')['predictions_verified']==5232


def test_check_even_when_not_saved(tmp_path,monkeypatch):
    cfg,data,l,p,origin=sample(monkeypatch);r=origin['503'];r['trace']['1']='wrong'
    make=lambda:PrimeEngine(cfg,l,503,r['shared'])
    with pytest.raises(ValueError,match='control stream'):d.train(tmp_path,'toy',make,lambda:(data,p),r,1)
    assert not list(tmp_path.glob('step-*'))


def test_reject_provenance_drift_prior_to_training(tmp_path):
    f=tmp_path/'freeze.json';f.write_text('{}')
    with pytest.raises(ValueError,match='parent freeze'):d.controls(SimpleNamespace(run=tmp_path,freeze_sha=d.PARENT))


def test_changed_target_before_first_update(tmp_path,monkeypatch):
    cfg,data,l,p,origin=sample(monkeypatch);r=origin['503'];data.types[105,0]+=1
    make=lambda:PrimeEngine(cfg,l,503,r['shared'])
    with pytest.raises(ValueError,match='target identity'):d.train(tmp_path,'toy',make,lambda:(data,p),r,1)
    assert not list(tmp_path.glob('step-*'))
