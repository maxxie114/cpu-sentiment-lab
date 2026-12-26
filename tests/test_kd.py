"""Offline regression checks for the CPU knowledge-distillation protocol."""
from copy import deepcopy
import math

import pytest
import torch
from torch.nn import functional as F

from cpu_sentiment import kd
from cpu_sentiment.data import Row
from cpu_sentiment.kd_cache import cache, identity, verify_labels
from cpu_sentiment.model import batchize, load_bundle, predict_one, save_bundle
from cpu_sentiment.util import get_json, put_json


def test_temperature_kl_batchmean_and_teacher_detached():
    student = torch.tensor([[1.,-1.],[-.3,.3]], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor([[-2.,2.],[.8,-.8]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([1,0])
    alpha, temp, smoothing = .45, 3., .04
    pt = (teacher.detach()/temp).softmax(-1)
    ps = (student/temp).softmax(-1)
    reference = (1-alpha)*F.cross_entropy(student, labels, label_smoothing=smoothing)
    reference += alpha * temp**2 * (pt*(pt.log()-ps.log())).sum(1).mean()
    value = kd.objective(student, labels, teacher, alpha, temp, smoothing)
    torch.testing.assert_close(value, reference, atol=1e-12, rtol=1e-12)
    expected, = torch.autograd.grad(reference, student)
    value.backward()
    torch.testing.assert_close(student.grad, expected)
    assert teacher.grad is None
    torch.testing.assert_close(kd.objective(student, labels, None, 0, 1, smoothing),
                               F.cross_entropy(student, labels, label_smoothing=smoothing))
    assert math.isclose(kd.objective(student, labels, student, 1, 2, 0).item(), 0., abs_tol=1e-12)
    with pytest.raises(ValueError, match='align'):
        kd.objective(student, labels, teacher[:1], alpha, temp, smoothing)


def rows():
    return [Row('train:1','Film',0), Row('glue-train:5','an actor',1), Row('train:2','The end',1)]


def test_cache_resumes_without_rescoring_and_tracks_original_order(tmp_path):
    ident = identity(rows(), {'max_length':128})
    seq = [[1],[2],[3]]
    def score(batch):
        if batch == [[3]]:
            raise TimeoutError('simulated interruption')
        return torch.tensor([[float(i[0]),-float(i[0])] for i in batch])
    with pytest.raises(TimeoutError):
        cache(tmp_path, ident, seq, score, 2)
    with pytest.raises(ValueError, match='Incomplete'):
        cache(tmp_path, ident, chunk_size=2)
    def resume(batch):
        assert batch == [[3]]
        return torch.tensor([[3.,-3.]])
    expected = torch.tensor([[1.,-1.],[2.,-2.],[3.,-3.]])
    torch.testing.assert_close(cache(tmp_path, ident, seq, resume, 2), expected)
    torch.testing.assert_close(cache(tmp_path, ident, chunk_size=2), expected)


def test_cache_rejects_row_text_label_class_token_revision_and_digest_changes(tmp_path):
    r = rows()
    ident = identity(r, {'max_length':128})
    cache(tmp_path, ident, [[1],[2],[3]], lambda batch: torch.zeros(len(batch),2), 2)
    changed_class, changed_rev = deepcopy(ident), deepcopy(ident)
    changed_class['labels'].reverse()
    changed_rev['revision'] = 'unlocked'
    variants = [changed_class, changed_rev, identity(r, {'max_length':48}),
                identity(r[::-1], {'max_length':128}),
                identity([Row(r[0].id,'different',0),*r[1:]], {'max_length':128}),
                identity([Row(r[0].id,r[0].text,1),*r[1:]], {'max_length':128})]
    for variant in variants:
        with pytest.raises(ValueError, match='identity mismatch'):
            cache(tmp_path, variant, chunk_size=2)
    path = tmp_path/'manifest.json'
    manifest = get_json(path)
    bad = deepcopy(manifest)
    bad['chunks'][0]['start'] = 1
    put_json(path, bad)
    with pytest.raises(ValueError, match='alignment mismatch'):
        cache(tmp_path, ident, chunk_size=2)
    put_json(path, manifest)
    shard = tmp_path/manifest['chunks'][0]['file']
    shard.write_bytes(shard.read_bytes()+b'bad')
    with pytest.raises(ValueError, match='hash mismatch'):
        cache(tmp_path, ident, chunk_size=2)


def test_split_paths_and_label_order(tmp_path, monkeypatch):
    for split in ('dev','test','glue-dev','glue-test'):
        with pytest.raises(ValueError, match='only training'):
            identity([Row(f'{split}:1','unique',1)], {})
    verify_labels({0:'NEGATIVE',1:'POSITIVE'}, {'NEGATIVE':0,'POSITIVE':1})
    with pytest.raises(ValueError, match='class order'):
        verify_labels({1:'NEGATIVE',0:'POSITIVE'}, {'NEGATIVE':1,'POSITIVE':0})
    seen = []
    monkeypatch.setattr(kd,'load_split',lambda folder, split: seen.append(split) or [])
    monkeypatch.setattr(kd,'read_phrases',lambda path: seen.append(path.name) or [])
    with pytest.raises(ValueError, match='audited train sizes'):
        kd.training_records(tmp_path)
    assert seen == ['train','dev',kd.SHARD]


def test_kd_bundle_is_legacy_chat_compatible_and_masks_non_pad_values(tmp_path):
    cfg = dict(arch=dict(width=16, layers=1, heads=4, dropout=.2, pool='mean_max',
                         embedding_std=.04, position_std=.012), max_len=12)
    vocab = {'slow':2,'movie':3,'fun':4}
    model = kd.init_model(vocab,cfg,17).eval()
    meta = dict(kd.model_spec(vocab,cfg),distillation={'version':1,'temperature':2})
    save_bundle(tmp_path,model,vocab,meta)
    loaded, tok, saved = load_bundle(tmp_path)
    assert saved == meta and tok == vocab
    ids, mask = batchize([[2], [4, 3]])
    changed = ids.clone()
    changed[~mask] = 4
    with torch.inference_mode():
        torch.testing.assert_close(model(ids,mask), loaded(changed,mask))
    assert predict_one(model,vocab,meta,'fun movie') == predict_one(loaded,tok,saved,'fun movie')


def test_paired_correctness_and_deterministic_bootstrap():
    cfg = dict(bootstrap_seed=17,bootstrap_replicates=1000)
    a = kd.paired([0,1,0,1],[0,1,0,0],[1,0,0,1], cfg)
    assert a['accuracy_delta']==.25 and a['a_only_correct']==2 and a['b_only_correct']==1
    assert a == kd.paired([0,1,0,1],[0,1,0,0],[1,0,0,1], cfg)
    assert kd.paired([0,1],[1,1],[1,1],cfg)['paired_row_bootstrap_95']==[0.,0.]
