from types import SimpleNamespace

import pytest
import torch

from cpu_sentiment import phrase_symmetric_train as m


def test_target_graph_parity_and_zero_teacher_weight():
    cfg = {'gold_target_margin': 5., 'temperature': 2.5, 'teacher_margin_cap': 5.}
    labels = torch.tensor([0, 1])
    teacher = torch.tensor([[1., -1.], [-.5, .5]])
    a = torch.tensor([[.2, -.3], [-.1, .4]], requires_grad=True)
    b = a.detach().clone().requires_grad_()
    gold, unused = m.old.target_losses(a, labels, teacher, cfg)
    expected = 1.0 * gold + 0.0 * unused
    gold2, unused2 = m.old.target_losses(b, labels, teacher * 3, cfg)
    actual = 1.0 * gold2 + 0.0 * unused2
    expected.backward(); actual.backward()
    assert torch.equal(expected, actual)
    assert torch.equal(a.grad, b.grad)
    assert unused2.grad_fn is not None


def test_slot_guard_rejects_label_length_and_count_mismatch():
    row = m.cache.Row
    cohorts = {'old': [row('o', 'one', 0), row('p', 'two', 1)],
               'broad': [row('b', 'uno', 0), row('c', 'dos', 1)]}
    seq = {'old': [[1, 2], [1, 2, 3]], 'broad': [[9, 8], [8, 9, 10]]}
    m.validate_slots(cohorts, seq)
    with pytest.raises(ValueError, match='length'):
        m.validate_slots(cohorts, {'old': seq['old'], 'broad': [[9], [8, 9, 10]]})
    with pytest.raises(ValueError, match='count'):
        m.validate_slots(cohorts, {'old': seq['old'], 'broad': [[9, 8]]})
    cohorts['broad'][0] = row('b', 'uno', 1)
    with pytest.raises(ValueError, match='Label'):
        m.validate_slots(cohorts, seq)


def test_plan_uses_selected_n_and_exactly_one_pass():
    cfg = {'phrases_per_batch': 32, 'roots_per_batch': 48}
    for n in (512, 514, 1204):
        p = m.old.plan(461, n, 6047, cfg)
        assert len(p) == (n + 31) // 32
        assert sorted(i for batch in p for i in batch['phrases']) == list(range(n))
        assert all(len(batch['roots']) == 48 for batch in p)
        assert p == m.old.plan(461, n, 6047, cfg)


def test_selection_lock_range_balance_and_hashes(tmp_path):
    row = m.cache.Row
    cohorts = {arm: [row(f'{arm}-{i}', f'{arm} text {i}', i % 2) for i in range(1205)]
               for arm in m.ARMS}
    ix = list(range(512))
    payload = dict(indices=ix, selection_salt=m.sym.SALT,
                   **{arm + '_selected_sha256': m.cache.rowdigest([cohorts[arm][i] for i in ix]) for arm in m.ARMS})
    m.put_json(tmp_path / 'precommit.json', {'unit': True})
    m.put_json(tmp_path / 'selection.json', payload)
    m.put_json(tmp_path / 'selection-lock.json', {'sha256': m.sha256(tmp_path / 'selection.json'),
        'precommit_sha256': m.sha256(tmp_path / 'precommit.json'), 'selection_salt': m.sym.SALT, 'selected_indices_sha256': m.digest(ix)})
    assert m.select_rows(tmp_path, cohorts)[0] == ix
    payload['indices'][-1] = 0
    m.put_json(tmp_path / 'selection.json', payload)
    with pytest.raises(ValueError, match='lock'):
        m.select_rows(tmp_path, cohorts)
    m.put_json(tmp_path / 'selection-lock.json', {'sha256': m.sha256(tmp_path / 'selection.json'),
        'precommit_sha256': m.sha256(tmp_path / 'precommit.json'), 'selection_salt': m.sym.SALT, 'selected_indices_sha256': m.digest(payload['indices'])})
    with pytest.raises(ValueError, match='indices'):
        m.select_rows(tmp_path, cohorts)


def test_freeze_and_dev_barriers(tmp_path):
    a = SimpleNamespace(out=tmp_path)
    with pytest.raises(ValueError, match='Freeze required'):
        m.dev(a)
    assert not (tmp_path / 'dev-opened.json').exists()
    (tmp_path / 'dev-opened.json').write_text('{}')
    with pytest.raises(ValueError, match='Freeze or dev marker'):
        m.freeze(a)
    with pytest.raises(ValueError, match='frozen|development'):
        m.fit(a)


def test_pair_guard_compares_final_state_and_all_forward_traces():
    p = [{'rng_trace': ['x', 'y'], 'post_update_rng_sha256': 'final'} for _ in range(2)]
    m.validate_pair(p)
    p[1]['post_update_rng_sha256'] = 'changed'
    with pytest.raises(ValueError, match='post-update'):
        m.validate_pair(p)
    p[1]['post_update_rng_sha256'] = 'final'
    p[1]['rng_trace'] = ['x', 'z']
    with pytest.raises(ValueError, match='traces'):
        m.validate_pair(p)


def test_dev_revalidates_frozen_records_before_marker(tmp_path, monkeypatch):
    cfg = {'seeds': [461, 467], 'phrases_per_batch': 32, 'roots_per_batch': 1}
    coh = {'old': [None] * 512}
    roots = [None] * 20
    monkeypatch.setattr(m, 'setup', lambda a: (cfg, coh, roots, [], [], None))
    plans = {str(s): 'plan' for s in cfg['seeds']}
    monkeypatch.setattr(m, 'lock', lambda *args: {'batch_plan_sha256': plans})
    m.put_json(tmp_path / 'lock.json', {'locked': True})
    arms = [dict(arm=arm, seed=seed) for seed in cfg['seeds'] for arm in m.ARMS]
    m.put_json(tmp_path / 'freeze.json', {'lock_sha256': m.sha256(tmp_path / 'lock.json'), 'arms': arms})
    monkeypatch.setattr(m, 'validate_done', lambda *args: {'different': True})
    with pytest.raises(ValueError, match='Frozen record changed'):
        m.dev(SimpleNamespace(out=tmp_path))
    assert not (tmp_path / 'dev-opened.json').exists()


def test_precommit_requires_exact_source_map(tmp_path, monkeypatch):
    value = m.sha256(m.Path(m.__file__))
    monkeypatch.setattr(m, 'source_hashes', lambda: {'phrase_symmetric_train.py': value})
    name = 'src/cpu_sentiment/phrase_symmetric_train.py'
    m.put_json(tmp_path / 'precommit.json', {'sources': {name: value}})
    assert m.verify_precommit(tmp_path) == m.sha256(tmp_path / 'precommit.json')
    m.put_json(tmp_path / 'precommit.json', {'sources': {name: 'changed'}})
    with pytest.raises(ValueError, match='sources'):
        m.verify_precommit(tmp_path)


def test_selection_publication_guard_detects_changed_payload(tmp_path):
    for name in ('selection.json', 'selection-lock.json', 'precommit.json'):
        (tmp_path / name).write_bytes(name.encode())
    with m.ZipFile(tmp_path/'selection.zip', 'w') as z:
        for name in ('selection.json', 'selection-lock.json'):z.write(tmp_path/name, name)
    (tmp_path/'selection-public.zip').write_bytes((tmp_path/'selection.zip').read_bytes())
    proof = {'public_download_verified': True, 'share_url': 'https://pub.hyperagent.com/api/published/test/selection.zip', 'archive_sha256': m.sha256(tmp_path/'selection.zip'),
             'selection_sha256': m.sha256(tmp_path/'selection.json'),
             'selection_lock_sha256': m.sha256(tmp_path/'selection-lock.json'),
             'precommit_sha256': m.sha256(tmp_path/'precommit.json')}
    m.put_json(tmp_path/'selection-proof.json', proof)
    assert m.validate_selection_proof(tmp_path)==m.sha256(tmp_path/'selection-proof.json')
    (tmp_path/'selection.json').write_text('changed')
    with pytest.raises(ValueError,match='publication proof'):
        m.validate_selection_proof(tmp_path)
