"""Focused offline/unit checks. No study fitting, scoring or test-input access."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cpu_sentiment import full_root_penalty as m


@pytest.mark.parametrize('seed', m.SEEDS)
def test_plan_covers_roots_and_cycles_all_phrase_slots(seed):
    plan = m.make_plan(seed)
    assert plan == m.make_plan(seed)
    assert len(plan) == 126
    roots = [i for step in plan for i in step['roots']]
    phrases = [i for step in plan for i in step['phrases']]
    assert sorted(roots) == list(range(6047))
    assert [len(step['roots']) for step in plan] == [48]*125 + [47]
    assert all(len(step['phrases']) == 32 for step in plan)
    assert len(phrases) == 4032 and set(Counter(phrases).values()) == {5, 6}
    for start in range(0, 756*5, 756):
        assert sorted(phrases[start:start+756]) == list(range(756))
    assert len(set(phrases[756*5:])) == 252
    rng = np.random.default_rng(seed)
    assert roots == rng.permutation(6047).tolist()
    expected = []
    for _ in range(6):
        expected.extend(rng.permutation(756).tolist())
    assert phrases == expected[:4032]


def test_plan_rejects_wrong_dimensions_and_seed():
    for args in ((462, 6047, 756), (461, 6046, 756), (461, 6047, 757)):
        with pytest.raises(ValueError):
            m.make_plan(*args)
    assert m.make_plan(461) != m.make_plan(467)
    assert len(m.ARMS) == len(set(m.ARMS)) == 8


def test_sham_and_penalty_use_same_graph_and_alpha_zero_gradient_parity():
    model = torch.nn.Linear(2, 1)
    ref = m.sp.parameter_reference(model)
    with torch.no_grad():
        model.weight.add_(1)
    def gradient(condition, alpha):
        model.zero_grad(set_to_none=True)
        reg = m.sp.starting_point_penalty(model, ref, alpha=alpha)
        root = model.weight.square().sum()
        gold = model.bias.square().sum()
        teacher = model.weight.sum()*0
        loss, task = m.objective(root, gold, teacher, reg, {'phrase_weight': .4}, condition)
        assert loss.grad_fn is not None and reg.grad_fn is not None
        loss.backward()
        return loss.detach(), [p.grad.clone() for p in model.parameters()]
    a, ga = gradient('sham', .01)
    b, gb = gradient('l2sp', 0.)
    assert torch.equal(a, b)
    assert all(torch.equal(x, y) for x, y in zip(ga, gb))
    _, gc = gradient('l2sp', .01)
    assert not torch.equal(ga[0], gc[0])
    assert all(not p.requires_grad and p.data_ptr() != dict(model.named_parameters())[n].data_ptr() for n, p in ref.items())


@pytest.mark.parametrize('bad_index', range(4))
def test_nonfinite_loss_component_rejected_even_at_zero_multiplier(bad_index):
    values = [torch.tensor(1.) for _ in range(4)]
    values[bad_index] = torch.tensor(float('nan'))
    with pytest.raises(ValueError, match='Nonfinite'):
        m.objective(*values, {'phrase_weight': .4}, 'sham')


def test_source_lengths_and_paired_slots_are_required(monkeypatch):
    cfg = dict(seeds=[461, 467], epochs=1, roots_per_batch=48, phrases_per_batch=32,
               learning_rate=.000065, weight_decay=.02, gradient_clip=1., bootstrap_replicates=10000)
    rows = [SimpleNamespace(label=0)]*756
    coh = {'old': rows, 'broad': rows}
    data = {'old': [([1, 2], 0)]*756, 'broad': [([3, 4], 0)]*756}
    result = (cfg, coh, [0]*6047, [], [], data, [0]*6047, [],
              {'old': [0]*756, 'broad': [0]*756}, [0]*6047, None)
    assert m.validate_setup(result) is result
    bad = list(result); bad[5] = dict(data, broad=data['broad'][:-1])
    with pytest.raises(ValueError, match='lengths'):
        m.validate_setup(tuple(bad))
    bad = list(result); bad[5] = dict(data, broad=[([3], 0)] + data['broad'][1:])
    with pytest.raises(ValueError, match='slot mismatch'):
        m.validate_setup(tuple(bad))


def test_output_guard_exact_path_and_lock_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    monkeypatch.setattr(m, 'OUT', tmp_path/'fullroot-run-v1')
    wrong = tmp_path/'wrong'
    with pytest.raises(ValueError, match='Unexpected output'):
        m.output_guard(SimpleNamespace(out=wrong))
    assert not wrong.exists()
    m.OUT.mkdir()
    m.output_guard(SimpleNamespace(out=m.OUT))
    (m.OUT/'.writer.lock').symlink_to(tmp_path/'target')
    with pytest.raises(ValueError, match='Unsafe writer lock'):
        m.output_guard(SimpleNamespace(out=m.OUT))
    assert not (tmp_path/'target').exists()


def test_inventory_rejects_unknowns_and_freeze_attempt_blocks_fit(tmp_path):
    d = tmp_path/'arms'/'old-sham-461'
    (d/'checkpoints'/'step-0042.pending').mkdir(parents=True)
    (d/'checkpoints'/'step-0084.interrupted-123').mkdir()
    m.inventory(tmp_path, 'fit')
    (d/'checkpoints'/'step-0016.pending').mkdir()
    with pytest.raises(ValueError, match='checkpoint'):
        m.inventory(tmp_path, 'fit')
    (d/'checkpoints'/'step-0016.pending').rmdir()
    (tmp_path/'freeze.json.tmp').write_text('partial')
    m.inventory(tmp_path, 'freeze')
    with pytest.raises(ValueError, match='Freeze attempted'):
        m.inventory(tmp_path, 'fit')


def test_inventory_rejects_unknown_cache_content_and_symlink(tmp_path):
    (tmp_path/'dev-opened.json').write_text('{}')
    d = tmp_path/'dev'/'old-sham-461'; d.mkdir(parents=True)
    for n in ('prediction.json', 'sha256.txt', 'surprise'):
        (d/n).write_text('x')
    with pytest.raises(ValueError, match='cache contents'):
        m.inventory(tmp_path, 'dev')
    (d/'surprise').unlink(); (d/'alias').symlink_to(d/'prediction.json')
    with pytest.raises(ValueError, match='Symlink'):
        m.inventory(tmp_path, 'dev')


def test_predecessor_and_metadata_inventory_are_explicit(monkeypatch):
    names = m.input_names()
    assert set(m.METADATA) <= set(names)
    assert m.BASE_TAR in names and len(names) == len(set(names))
    assert not any('.test' in n.lower() or '/dev/' in n or '/arms/' in n for n in names)
    good = {n: 'hash' for n in m.sp.OLD_INPUTS}
    monkeypatch.setattr(m.sp, 'safe_path', lambda root, name: root/name)
    m.sp.validate_predecessor_manifest({'inputs': good, 'sources': {}})
    with pytest.raises(ValueError, match='allowlist'):
        m.sp.validate_predecessor_manifest({'inputs': dict(good, **{'data/sst/stsa.binary.test': 'x'}), 'sources': {}})
    with pytest.raises(ValueError, match='source path'):
        m.sp.validate_predecessor_manifest({'inputs': good, 'sources': {'../secret': 'x'}})


def test_safe_path_disallows_escape_and_alias(tmp_path):
    (tmp_path/'source').mkdir(); (tmp_path/'source'/'x').write_text('x')
    (tmp_path/'link').symlink_to(tmp_path/'source', target_is_directory=True)
    assert m.sp.safe_path(tmp_path, 'source/x') == tmp_path/'source/x'
    for path in ('source/../source/x', 'source//x', '/absolute', 'link/x'):
        with pytest.raises(ValueError):
            m.sp.safe_path(tmp_path, path)


def test_preflight_rejects_data_inventory_before_any_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    monkeypatch.setattr(m, 'OUT', tmp_path/'fullroot-run-v1'); m.OUT.mkdir()
    monkeypatch.setattr(m, 'STUDY', tmp_path/'study')
    for p in (tmp_path/'data', tmp_path/'candidate', tmp_path/'teacher', tmp_path/'tree-data',
              tmp_path/'study'/'configs'):
        p.mkdir(parents=True)
    a = SimpleNamespace(out=m.OUT, data=tmp_path/'data', base=tmp_path/'candidate',
                        teacher=tmp_path/'teacher', tree_a=tmp_path/'tree-data/tree-a.txt',
                        tree_b=tmp_path/'tree-data/tree-b.txt', prior=tmp_path/'study/configs/repr-prespecified.json',
                        config=tmp_path/'study/configs/research-phrase-target-v1.json')
    monkeypatch.setattr(m.prior.tree, 'exact_entries', lambda *args: (_ for _ in ()).throw(ValueError('unexpected data entry')))
    monkeypatch.setattr(m, 'sha256', lambda *args: pytest.fail('hash before inventory'))
    with pytest.raises(ValueError, match='unexpected data entry'):
        m.preflight(a)


def test_checkpoint_pending_collision_and_identity_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(m.sp.time, 'time_ns', lambda: 42)
    cp = tmp_path/'checkpoints'; cp.mkdir()
    pending = cp/'step-0042.pending'; pending.mkdir(); (pending/'partial').write_text('new evidence')
    old = cp/'step-0042.interrupted-420000'; old.mkdir(); (old/'partial').write_text('old evidence')
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=.000065, weight_decay=.02, fused=True)
    state = dict(arm='old-sham', seed=461, lock_sha256='lock', plan_sha256='plan',
                 total_updates=126, next_batch=42, model=model.state_dict(), optimizer=opt.state_dict(),
                 rng=torch.get_rng_state(), rng_trace=['a'*64]*42, grad_norms=[.5]*42,
                 seconds=1., cpu_seconds=.9, sums=[1.]*5)
    m.sp.write_checkpoint(cp, state)
    assert (old/'partial').read_text() == 'old evidence'
    assert (cp/'step-0042.interrupted-420001'/'partial').read_text() == 'new evidence'
    loaded, digest = m.h.load_latest_checkpoint(cp, 'old-sham', 461, 'lock', 'plan', 126)
    m.validate_diagnostics(loaded, 42)
    assert digest == m.sha256(cp/'step-0042/state.pt')
    model.load_state_dict(loaded['model']); opt.load_state_dict(loaded['optimizer'])
    assert torch.equal(loaded['rng'], state['rng'])
    with pytest.raises(ValueError, match='identity'):
        m.h.load_latest_checkpoint(cp, 'old', 461, 'lock', 'plan', 126)
    with pytest.raises(ValueError, match='already exists'):
        m.sp.write_checkpoint(cp, state)


def test_bad_resume_diagnostics_rejected():
    state = dict(rng=torch.get_rng_state(), model={}, optimizer={}, rng_trace=['a'*64]*42,
                 grad_norms=[.1]*42, sums=[1.]*5, seconds=1., cpu_seconds=.9)
    m.validate_diagnostics(state, 42)
    for bad in (dict(state, grad_norms=[float('nan')]*42), dict(state, sums=[1., 2., float('inf'), 4., 5.]),
                dict(state, rng_trace=['invalid']*42), dict(state, seconds=float('nan'))):
        with pytest.raises(ValueError, match='diagnostics'):
            m.validate_diagnostics(bad, 42)
    with pytest.raises(ValueError,match='RNG state'):
        m.validate_diagnostics(dict(state,rng=torch.tensor([1],dtype=torch.uint8)),42)


def test_duplicate_freeze_records_fail_before_validation(tmp_path, monkeypatch):
    records = []
    for name in m.ARMS:
        arm, seed = name.rsplit('-', 1); records.append({'arm': arm, 'seed': int(seed)})
    monkeypatch.setattr(m, 'validate_done', lambda *a: pytest.fail('duplicate freeze passed inventory'))
    with pytest.raises(ValueError, match='duplicate'):
        m.frozen_records(tmp_path, {'protocol_sha256': 'hash', 'arms': records+[records[0]]}, 'hash')


def test_pair_rng_mismatch_blocks_freeze_validation(tmp_path, monkeypatch):
    records = []
    for name in m.ARMS:
        arm, seed = name.rsplit('-', 1)
        records.append({'arm': arm, 'seed': int(seed), 'rng_trace': ['x'], 'post_update_rng_sha256': 'q'})
    monkeypatch.setattr(m, 'validate_done', lambda d, arm, seed, *args: next(r for r in records if r['arm'] == arm and r['seed'] == seed))
    m.frozen_records(tmp_path, {'protocol_sha256': 'hash', 'arms': records}, 'hash')
    records[1]['post_update_rng_sha256'] = 'different'
    with pytest.raises(ValueError, match='RNG'):
        m.frozen_records(tmp_path, {'protocol_sha256': 'hash', 'arms': records}, 'hash')


def test_nonfinite_prediction_metric_rejected():
    gold = np.array([0, 1])
    value = {'n': 2, 'predictions': [0, 1], 'correct': 2, 'accuracy': 1., 'cross_entropy': .2}
    m.sp.validate_prediction_metrics(value, gold)
    for field in ('accuracy', 'cross_entropy'):
        with pytest.raises(ValueError, match='metric'):
            m.sp.validate_prediction_metrics(dict(value, **{field: float('nan')}), gold)


def test_no_dev_before_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'verify_protocol', lambda *a: pytest.fail('premature dev'))
    with pytest.raises(ValueError, match='Freeze required'):
        m.dev(SimpleNamespace(out=tmp_path))
    assert not (tmp_path/'dev-opened.json').exists()


def test_protocol_requires_preflight_before_reading_any_record(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'preflight', lambda *a: (_ for _ in ()).throw(ValueError('data allowlist')))
    monkeypatch.setattr(m, 'get_json', lambda *a: pytest.fail('protocol opened before input inventory'))
    with pytest.raises(ValueError, match='data allowlist'):
        m.verify_protocol(SimpleNamespace(out=tmp_path))


def test_dev_validates_every_frozen_record_before_marker_or_prediction(tmp_path, monkeypatch):
    protocol = tmp_path/'protocol.json'; protocol.write_text('{}')
    records = []
    for name in m.ARMS:
        arm, seed = name.rsplit('-', 1)
        records.append({'arm': arm, 'seed': int(seed), 'rng_trace': ['same'], 'post_update_rng_sha256': 'same'})
    freeze = {'protocol_sha256': m.sha256(protocol), 'arms': records, 'prior_freeze': m.sp.FREEZE,
              'primary': m.PROTOCOL_FIELDS['primary'], 'independent_evaluation_nominee': 'unchanged seed201',
              'post_prior_dev': True, 'original_test_opened': False}
    (tmp_path/'freeze.json').write_text(m.json.dumps(freeze))
    monkeypatch.setattr(m, 'verify_protocol', lambda *a: ({}, None, None, None, [], None, None, None, None, None, None))
    seen = []
    def checked(d, arm, seed, *_):
        seen.append(f'{arm}-{seed}')
        if len(seen) == 8:
            raise ValueError('bad eighth arm')
        return next(r for r in records if r['arm'] == arm and r['seed'] == seed)
    monkeypatch.setattr(m, 'validate_done', checked)
    monkeypatch.setattr(m.sp, 'treatment_prediction', lambda *a: pytest.fail('premature prediction'))
    with pytest.raises(ValueError, match='bad eighth arm'):
        m.dev(SimpleNamespace(out=tmp_path))
    assert len(seen) == 8 and not (tmp_path/'dev-opened.json').exists()


def test_optimizer_resume_rejects_changed_hyperparameters():
    import copy
    model=torch.nn.Linear(2,1)
    opt=torch.optim.AdamW(model.parameters(),lr=.000065,weight_decay=.02,fused=True)
    good=opt.state_dict();m.validate_optimizer(good,model)
    with pytest.raises(ValueError,match='Missing optimizer moments'):m.validate_optimizer(good,model,expected_step=42)
    model(torch.ones(1,2)).sum().backward();opt.step()
    stepped=opt.state_dict()
    for slot in stepped['state'].values():slot['step'].fill_(42)
    m.validate_optimizer(stepped,model,expected_step=42)
    bad=copy.deepcopy(stepped);bad['state'].pop(next(iter(bad['state'])))
    with pytest.raises(ValueError,match='Missing optimizer moments'):m.validate_optimizer(bad,model,expected_step=42)
    bad=copy.deepcopy(stepped);bad['state'][next(iter(bad['state']))]={}
    with pytest.raises(ValueError,match='Empty optimizer moments'):m.validate_optimizer(bad,model,expected_step=42)
    bad=copy.deepcopy(stepped);next(iter(bad['state'].values()))['step'].fill_(41)
    with pytest.raises(ValueError,match='step counter'):m.validate_optimizer(bad,model,expected_step=42)
    for name,value in [('lr',.01),('weight_decay',.03),('fused',False),('eps',.1)]:
        bad=copy.deepcopy(good);bad['param_groups'][0][name]=value
        with pytest.raises(ValueError,match='hyperparameters'):m.validate_optimizer(bad,model)
    bad=copy.deepcopy(good);bad['param_groups'][0]['params']=bad['param_groups'][0]['params'][:-1]
    with pytest.raises(ValueError,match='parameter identity'):m.validate_optimizer(bad,model)


def test_every_checkpoint_history_payload_is_bound(tmp_path):
    import copy
    model=torch.nn.Linear(1,1);opt=torch.optim.AdamW(model.parameters(),lr=.000065,weight_decay=.02,fused=True)
    model(torch.ones(1,1)).sum().backward();opt.step()
    traces=['a'*64]*126;norms=[.5]*126;last=None
    for step in m.CHECKPOINTS:
        saved_opt=copy.deepcopy(opt.state_dict())
        for slot in saved_opt['state'].values():slot['step'].fill_(step)
        state=dict(arm='old-sham',seed=461,lock_sha256='lock',plan_sha256='plan',total_updates=126,next_batch=step,
          model=model.state_dict(),optimizer=saved_opt,rng=torch.get_rng_state(),rng_trace=traces[:step],
          grad_norms=norms[:step],seconds=float(step),cpu_seconds=float(step),sums=[1.]*5)
        m.sp.write_checkpoint(tmp_path/'checkpoints',state);last=state
    hashes=m.validate_checkpoint_history(tmp_path,'old-sham',461,'lock','plan',model,last)
    assert set(hashes)=={'42','84','126'}
    p=tmp_path/'checkpoints'/'step-0084'/'state.pt';p.write_bytes(p.read_bytes()+b'corruption')
    with pytest.raises(ValueError,match='payload mismatch'):m.validate_checkpoint_history(tmp_path,'old-sham',461,'lock','plan',model,last)


def test_uninterrupted_and_resumed_synthetic_training_match_bitwise(tmp_path):
    def fresh():
        torch.manual_seed(818)
        model=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.Dropout(.2),torch.nn.Linear(3,1))
        ref=m.sp.parameter_reference(model);opt=torch.optim.AdamW(model.parameters(),lr=.000065,weight_decay=.02,fused=True)
        torch.manual_seed(191);return model,ref,opt
    x=torch.tensor([[1.,-1.],[.5,2.]]);y=torch.tensor([[.2],[-.1]])
    def update(model,ref,opt,trace,norms,sums):
        trace.append(m.prior.rng_hash(torch.random.get_rng_state()));opt.zero_grad(set_to_none=True)
        task=(model(x)-y).square().mean();reg=m.sp.starting_point_penalty(model,ref,alpha=.01);loss=task+reg
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);norms.append(float(norm));opt.step()
        sums[0]+=float(task.detach());sums[4]+=float(reg.detach())
    a,ar,ao=fresh();ta,na,sa=[],[],[0.]*5
    for _ in range(50):update(a,ar,ao,ta,na,sa)
    final_rng=torch.random.get_rng_state().clone()
    b,br,bo=fresh();tb,nb,sb=[],[],[0.]*5
    for _ in range(42):update(b,br,bo,tb,nb,sb)
    cp=tmp_path/'checkpoints'
    m.sp.write_checkpoint(cp,dict(arm='old-l2sp',seed=461,lock_sha256='lock',plan_sha256='plan',total_updates=126,
      next_batch=42,model=b.state_dict(),optimizer=bo.state_dict(),rng=torch.random.get_rng_state(),
      rng_trace=tb,grad_norms=nb,seconds=1.,cpu_seconds=.5,sums=sb))
    c,cr,co=fresh();state=m.restore_checkpoint(c,co,cp,'old-l2sp',461,'lock','plan')
    tc,nc,sc=state['rng_trace'],state['grad_norms'],state['sums']
    for _ in range(42,50):update(c,cr,co,tc,nc,sc)
    assert ta==tc and na==nc and sa==sc and torch.equal(final_rng,torch.random.get_rng_state())
    assert all(torch.equal(a.state_dict()[k],c.state_dict()[k]) for k in a.state_dict())
    da,dc=ao.state_dict(),co.state_dict();assert da['param_groups']==dc['param_groups']
    for k in da['state']:
        assert all(torch.equal(da['state'][k][z],dc['state'][k][z]) for z in da['state'][k])


def test_historical_checkpoint_with_wrong_model_shape_is_rejected(tmp_path):
    import copy
    model=torch.nn.Linear(1,1);opt=torch.optim.AdamW(model.parameters(),lr=.000065,weight_decay=.02,fused=True)
    model(torch.ones(1,1)).sum().backward();opt.step()
    trace=['a'*64]*126;norms=[.5]*126;last=None
    for step in m.CHECKPOINTS:
        o=copy.deepcopy(opt.state_dict())
        for slot in o['state'].values():slot['step'].fill_(step)
        weights={k:v.clone() for k,v in model.state_dict().items()}
        if step==42:weights['weight']=torch.ones(2,2)
        state=dict(arm='old-sham',seed=461,lock_sha256='lock',plan_sha256='plan',total_updates=126,next_batch=step,
          model=weights,optimizer=o,rng=torch.get_rng_state(),rng_trace=trace[:step],grad_norms=norms[:step],
          seconds=float(step),cpu_seconds=float(step),sums=[1.]*5)
        m.sp.write_checkpoint(tmp_path/'checkpoints',state);last=state
    with pytest.raises(ValueError,match='Checkpoint model tensor mismatch'):
        m.validate_checkpoint_history(tmp_path,'old-sham',461,'lock','plan',model,last)


def test_resume_rejects_missing_prior_checkpoint_before_loading_model(tmp_path):
    import copy
    model=torch.nn.Linear(1,1);opt=torch.optim.AdamW(model.parameters(),lr=.000065,weight_decay=.02,fused=True)
    model(torch.ones(1,1)).sum().backward();opt.step()
    state_opt=copy.deepcopy(opt.state_dict())
    for slot in state_opt['state'].values():slot['step'].fill_(84)
    other={k:v.clone()+1 for k,v in model.state_dict().items()}
    state=dict(arm='old-sham',seed=461,lock_sha256='lock',plan_sha256='plan',total_updates=126,next_batch=84,
      model=other,optimizer=state_opt,rng=torch.get_rng_state(),rng_trace=['a'*64]*84,grad_norms=[.5]*84,
      seconds=84.,cpu_seconds=80.,sums=[1.]*5)
    cp=tmp_path/'checkpoints';m.sp.write_checkpoint(cp,state)
    before={k:v.clone() for k,v in model.state_dict().items()}
    with pytest.raises(ValueError,match='Missing required checkpoint history'):
        m.restore_checkpoint(model,opt,cp,'old-sham',461,'lock','plan')
    assert all(torch.equal(before[k],model.state_dict()[k]) for k in before)
