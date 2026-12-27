from types import SimpleNamespace
import numpy as np
import pytest
import torch
import evaluate_frozen as ev
import audit_predictions as au


def test_missing_freeze_precedes_loader(tmp_path,monkeypatch):
    monkeypatch.setattr(ev,'inputs',lambda *a:pytest.fail('dev opened'))
    with pytest.raises(ValueError,match='freeze required'):ev.execute(SimpleNamespace(run=tmp_path))


def test_changed_freeze_precedes_loader(tmp_path,monkeypatch):
    (tmp_path/'freeze.json').write_text('{}')
    monkeypatch.setattr(ev,'inputs',lambda *a:pytest.fail('dev opened'))
    with pytest.raises(ValueError,match='freeze pin'):
        ev.preflight(SimpleNamespace(run=tmp_path,freeze_sha='incorrect'))


def test_prediction_artifacts_never_overwritten(tmp_path):
    ev.evidence_dir(tmp_path);(tmp_path/'orphan').touch()
    with pytest.raises(ValueError,match='preserve'):ev.evidence_dir(tmp_path)


def test_unknown_inputs_rejected_before_load(tmp_path,monkeypatch):
    for n in ev.SST_NAMES:(tmp_path/n).touch()
    (tmp_path/'other').touch()
    monkeypatch.setattr(ev,'load_split',lambda *a:pytest.fail('unexpected data read'))
    with pytest.raises(ValueError):ev.inputs(tmp_path,tmp_path)


@pytest.mark.parametrize('drift',['ties','bool','float','nan','truncated','wrong ID','wrong CE','wrong digest','marker','correct','unknown field'])
def test_cache_validation(drift):
    z=torch.tensor([[1.,1.],[1.,2.],[-1.,-2.]])
    y=[0,1,1];r=ev.cache_record('arm','hash',z,y,'marker')
    assert ev.verify_cache(r,'arm','hash',y,'marker')['correct']==2
    if drift=='ties':r['predictions'][0]=1;r['correct']=1
    if drift=='bool':r['predictions'][1]=True
    if drift=='float':r['predictions'][0]=0.
    if drift=='nan':r['logits'][0][0]=float('nan')
    if drift=='truncated':r['predictions'].pop()
    if drift=='wrong ID':r['name']='other'
    if drift=='wrong CE':r['cross_entropy']+=.01
    if drift=='wrong digest':r['endpoint']='other'
    if drift=='marker':r['marker']='other'
    if drift=='correct':r['correct']=1
    if drift=='unknown field':r['arbitrary']=42
    with pytest.raises(ValueError):ev.verify_cache(r,'arm','hash',y,'marker')


def test_batch_order_and_final_short_batch():
    class Echo(torch.nn.Module):
        def forward(self,x,mask):return torch.stack([x[:,1],mask.sum(1)],1).float()
    data=[[101,i,102] for i in range(1,206)]
    z=ev.predict(Echo(),data);assert z[:,0].tolist()==list(range(1,206));assert (z[:,1]==3).all()


def test_independent_contrasts_and_shared_resamples():
    rng=np.random.default_rng(322);pred={n:rng.integers(2,size=127).tolist() for n in ev.study.NAMES}
    keys=[str(i) for i in range(127)];gold=rng.integers(2,size=127).tolist()
    hits={n:[int(a==b) for a,b in zip(v,gold)] for n,v in pred.items()}
    c=ev.pa.estimates(keys,gold,pred)['contrasts'];order=sorted(range(127),key=keys.__getitem__)
    r=au.statistics_from_hits(hits,order,c);assert set(r)=={'anneal_minus_edit','edit_minus_replay'}
    c['anneal_minus_edit']['descriptive_percentile_95'][0]+=.03
    with pytest.raises(ValueError,match='bootstrap'):au.statistics_from_hits(hits,order,c)


def test_last_endpoint_failure_blocks_every_prediction(tmp_path,monkeypatch):
    from types import SimpleNamespace
    run=tmp_path/'run';run.mkdir();out=tmp_path/'scores';sst=tmp_path/'sst';cache=tmp_path/'cache'
    protocol={'arms':ev.study.NAMES,'original_test_opened':False,'initial':{str(k):'start' for k in ev.study.SEEDS},
              'plans':{str(k):'plan' for k in ev.study.SEEDS}}
    ph=run/'protocol.json';ph.write_bytes(ev.encoded(protocol));monkeypatch.setattr(ev,'PROTOCOL',ev.sha256(ph))
    record={'steps':5082,'trace':'value','rng':'rng','charged_s':0.0}
    fr={'arms':{n:record for n in ev.study.NAMES},'nominee':'unchanged seed201','protocol':ev.PROTOCOL,'original_test_opened':False}
    freeze=run/'freeze.json';freeze.write_bytes(ev.encoded(fr))
    for n in ev.study.NAMES:(run/'arms'/n).mkdir(parents=True)
    config=tmp_path/'config';config.touch();archive=tmp_path/'archive';archive.touch()
    a=SimpleNamespace(run=run,out=out,config=config,archive=archive,cache=cache,sst=sst,tokenizer=tmp_path/'tok',freeze_sha=ev.sha256(freeze))
    visited=[]
    def reject_last(folder,*args):
        visited.append(folder.name)
        if len(visited)==9:raise ValueError('ninth endpoint changed')
        return record,{}
    monkeypatch.setattr(ev.study,'check_done',reject_last);monkeypatch.setattr(ev.study,'verify_public',lambda *x:None)
    monkeypatch.setattr(ev.study,'audit_cache',lambda *x:(None,{}));monkeypatch.setattr(ev.study,'protocol',lambda *x:protocol)
    monkeypatch.setattr(ev.study,'LAYOUT',SimpleNamespace(boundaries=[]))
    monkeypatch.setattr(ev.torch,'load',lambda *x,**kw:dict(student={},rng='rng'))
    monkeypatch.setattr(ev.engine,'Engine',lambda *x:SimpleNamespace(restore=lambda *x:None,trace=[],stats=[]))
    monkeypatch.setattr(ev.engine,'tensor_hash',lambda x:'rng');monkeypatch.setattr(ev,'digest',lambda x:'value')
    monkeypatch.setattr(ev,'load_file',lambda *a:{})
    monkeypatch.setattr(ev,'inputs',lambda *a:pytest.fail('dev inputs accessed'))
    monkeypatch.setattr(ev,'predict',lambda *a:pytest.fail('inference began'))
    with pytest.raises(ValueError,match='ninth endpoint changed'):ev.execute(a)
    assert visited==ev.study.NAMES and not out.exists()


def test_analyst_inputs_fail_closed_on_malformed_typed_logits():
    with pytest.raises(ValueError):ev.cache_record('x','y',torch.zeros((2,3)),[0,1],'digest')
    with pytest.raises(ValueError):ev.cache_record('x','y',torch.zeros((2,2),dtype=torch.float64),[0,1],'digest')
