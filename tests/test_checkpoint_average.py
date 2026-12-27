from types import SimpleNamespace
import pytest
import torch
from cpu_sentiment import checkpoint_average as m


def test_average_same_trajectory_tensors_and_fixed_buffer():
    a={'w':torch.tensor([1.,3.]),'count':torch.tensor(4)}
    b={'w':torch.tensor([3.,9.]),'count':torch.tensor(4)}
    out=m.average_states(a,b)
    assert torch.equal(out['w'],torch.tensor([2.,6.])) and int(out['count'])==4
    assert torch.equal(a['w'],torch.tensor([1.,3.]))
    tiny=torch.nextafter(torch.tensor(0.,dtype=torch.float32),torch.tensor(1.,dtype=torch.float32))
    assert torch.equal(m.average_states({'tiny':tiny},{'tiny':tiny})['tiny'],tiny)


def test_average_rejects_nonfinite_incompatible_or_changed_buffer():
    with pytest.raises(ValueError):m.average_states({'x':torch.tensor([float('nan')])},{'x':torch.tensor([1.])})
    with pytest.raises(ValueError):m.average_states({'x':torch.ones(1)},{'x':torch.ones(2)})
    with pytest.raises(ValueError):m.average_states({'x':torch.tensor(1)},{'x':torch.tensor(2)})
    with pytest.raises(ValueError):m.average_states({'x':torch.ones(1)},{'y':torch.ones(1)})
    with pytest.raises(ValueError):m.average_states({'x':torch.ones(1,dtype=torch.float64)},{'x':torch.ones(1,dtype=torch.float64)})


def test_dev_cannot_open_before_freeze(tmp_path):
    with pytest.raises(ValueError,match='Freeze required'):m.dev(SimpleNamespace(out=tmp_path))
    assert not (tmp_path/'dev-opened.json').exists()


def test_freeze_refuses_existing_dev_marker(tmp_path):
    (tmp_path/'dev-opened.json').write_text('{}')
    with pytest.raises(ValueError,match='Already frozen'):m.freeze(SimpleNamespace(out=tmp_path))


def test_inventory_rejects_unbound_dev_and_unknown_entries(tmp_path):
    (tmp_path/'unrelated').write_text('x')
    with pytest.raises(ValueError,match='Unexpected output'):m.check_inventory(tmp_path,'build')
    (tmp_path/'unrelated').unlink();(tmp_path/'dev').mkdir()
    with pytest.raises(ValueError,match='dev evidence'):m.check_inventory(tmp_path,'build')
    with pytest.raises(ValueError,match='Unbound dev'):m.check_inventory(tmp_path,'dev')


def test_inventory_rejects_unknown_arm_contents(tmp_path):
    (tmp_path/'arms'/'old-461').mkdir(parents=True)
    (tmp_path/'arms'/'old-461'/'unrelated').write_text('x')
    with pytest.raises(ValueError,match='Unexpected arm entry'):m.check_inventory(tmp_path,'build')


def test_all_controls_checked_before_new_dev_inference(tmp_path,monkeypatch):
    proto=tmp_path/'protocol.json';proto.write_text('{}')
    rec=[]
    for name in m.NAMES:
        arm,seed=name.rsplit('-',1);row={'arm':arm,'seed':int(seed),'bundle_sha256':{}}
        d=tmp_path/'arms'/name;d.mkdir(parents=True);m.put_json(d/'done.json',row);rec.append(row)
    m.put_json(tmp_path/'freeze.json',{'protocol_sha256':m.sha256(proto),'arms':rec})
    config=tmp_path/'prior.json';config.write_text('{}')
    monkeypatch.setattr(m,'check_inventory',lambda *a:None)
    monkeypatch.setattr(m,'validate_protocol',lambda a:({},{}))
    monkeypatch.setattr(m,'hashes',lambda p:{})
    monkeypatch.setattr(m,'check_bundle_identity',lambda *a:None)
    monkeypatch.setattr(m,'inputs',lambda *a:(None,None,None,[SimpleNamespace(label=0,text='x')],None,None))
    monkeypatch.setattr(m.h,'row_digest',lambda rows:'digest')
    monkeypatch.setattr(m,'controls',lambda *a:(_ for _ in ()).throw(ValueError('bad controls')))
    monkeypatch.setattr(m.h,'prediction_file',lambda *a:pytest.fail('new dev scoring started'))
    a=SimpleNamespace(out=tmp_path,data=tmp_path,prior=config,base=tmp_path)
    with pytest.raises(ValueError,match='bad controls'):m.dev(a)
    assert not (tmp_path/'dev-opened.json').exists()


def test_bundle_identity_rejects_wrong_vocab_or_configuration(tmp_path):
    base=tmp_path/'base';bundle=tmp_path/'bundle';base.mkdir();bundle.mkdir()
    meta={'kind':'wordpiece_repr_v1','arch':{'width':8}};rec={'arm':'old','seed':461}
    m.put_json(base/'model.json',meta);(base/'vocab.txt').write_text('fixed vocab')
    m.put_json(bundle/'model.json',m.derived_meta(meta,rec));(bundle/'vocab.txt').write_text('fixed vocab')
    m.check_bundle_identity(bundle,base,rec)
    (bundle/'vocab.txt').write_text('wrong vocab')
    with pytest.raises(ValueError,match='vocabulary'):m.check_bundle_identity(bundle,base,rec)
    (bundle/'vocab.txt').write_text('fixed vocab');m.put_json(bundle/'model.json',{'kind':'pretrained'})
    with pytest.raises(ValueError,match='configuration'):m.check_bundle_identity(bundle,base,rec)
