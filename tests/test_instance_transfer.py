import hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from cpu_sentiment import instance_transfer as m


def test_distinct_fixed_base_and_prespecified_new_seeds():
    assert m.CONFIG['seeds']==[431,433]
    assert m.BASE['model.safetensors']=='b26f37200bac8b58eaec1896ccd4b3dd2552255832cd4ab55590d746d5530dd3'
    assert m.EXPECTED_ARMS=={'sham-431','instance-431','sham-433','instance-433'}


def test_anchor_checks_independent_source_and_matching_repeated_logits(tmp_path,monkeypatch):
    path=tmp_path/'anchor.safetensors';path.write_bytes(b'cache')
    monkeypatch.setattr(m,'ANCHOR_HASH',hashlib.sha256(b'cache').hexdigest())
    monkeypatch.setattr(m,'ANCHOR_TENSOR_HASH','equal')
    info=dict(sha256=m.ANCHOR_HASH,rows_sha256=m.ROOTS_HASH,source=m.BASE['model.safetensors'],shape=[6047,2],
              source_archive_sha256=m.BASE_ARCHIVE_HASH,first_tensor_sha256='equal',second_tensor_sha256='equal')
    m.verify_anchor(path,info,m.ROOTS_HASH)
    for k,v in [('source_archive_sha256','wrong'),('second_tensor_sha256','different'),('source','other')]:
        q=dict(info);q[k]=v
        with pytest.raises(ValueError):m.verify_anchor(path,q,m.ROOTS_HASH)


def test_checkpoint_external_digest_and_identity_guard(tmp_path):
    state=dict(arm='sham',seed=431,lock_sha256='L',plan_sha256='P',total_updates=2,next_batch=1,
               rng_trace=['x'],model={'w':torch.tensor([1.])},rng=torch.get_rng_state())
    m.write_checkpoint(tmp_path,state)
    restored,h=m.load_latest_checkpoint(tmp_path,'sham',431,'L','P',2)
    assert h and torch.equal(restored['model']['w'],state['model']['w'])
    with pytest.raises(ValueError):m.load_latest_checkpoint(tmp_path,'instance',431,'L','P',2)
    p=tmp_path/'step-0001'/'state.pt';p.write_bytes(p.read_bytes()+b'tamper')
    with pytest.raises(ValueError,match='digest'):m.load_latest_checkpoint(tmp_path,'sham',431,'L','P',2)


def test_independent_base_checks_all_bundle_members(tmp_path,monkeypatch):
    names=['model.json','model.safetensors','vocab.txt','freeze.json'];expected={}
    for n in names:
        b=n.encode();(tmp_path/n).write_bytes(b);expected[n]=hashlib.sha256(b).hexdigest()
    monkeypatch.setattr(m,'INDEPENDENT_BASE',expected)
    m.verify_independent_base(tmp_path)
    (tmp_path/'model.json').write_text('changed')
    with pytest.raises(ValueError,match='bundle changed'):m.verify_independent_base(tmp_path)


def test_invalid_data_root_rejected_before_loader(tmp_path,monkeypatch):
    called=[]
    monkeypatch.setattr(m,'inputs',lambda *a:called.append(True))
    a=SimpleNamespace(data=tmp_path,prior=tmp_path/'config')
    with pytest.raises(ValueError,match='data root'):m.make_data(a)
    assert not called


def test_instance_loss_view_symmetry_and_previous_output_guard():
    a=torch.tensor([[1.,2.],[-1.,1.]],requires_grad=True);b=torch.tensor([[.8,1.],[0.,1.]],requires_grad=True)
    x=m.instance_loss(a,b);assert torch.allclose(x,m.instance_loss(b,a),atol=1e-6)
    x.backward();assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    args=SimpleNamespace(out=Path('/agent/workspace/recovery/replicate-run/arms/bad'),data=Path('/agent/workspace/recovery/data'),
                         base=Path('/agent/workspace/recovery/pretext-base'),control=Path('/agent/workspace/recovery/rdrop-run'))
    with pytest.raises(ValueError,match='overlaps'):m.output_guard(args)
