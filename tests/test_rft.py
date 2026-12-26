import copy
import json
from pathlib import Path

import pytest
import torch

from cpu_sentiment import rft
from cpu_sentiment.model import ScratchEncoder, batchize, load_bundle
from cpu_sentiment.rft_objective import clipped_surrogate, exact_kl, frozen_reference, normalize_rewards, sample_actions


@pytest.fixture(autouse=True)
def deterministic_cpu():
    rft.runtime(1)


def test_policy_gradient_increases_correct_action_probability():
    logits = torch.tensor([[0., 0.]], requires_grad=True)
    chosen = logits.log_softmax(-1)
    adv, _ = normalize_rewards(torch.tensor([[0., 1.]]), 1e-8)
    loss, outside, active = clipped_surrogate(chosen, chosen, adv, .2)
    loss.backward()
    assert logits.grad[0, 0] > 0 > logits.grad[0, 1]
    assert outside.item() == active.item() == 0


def test_degenerate_groups_give_exact_zero_and_finite_gradient():
    rewards = torch.tensor([[0., 0.], [1., 1.], [0., 1.]])
    adv, zero = normalize_rewards(rewards, 1e-8)
    assert zero.tolist() == [True, True, False]
    assert torch.equal(adv[:2], torch.zeros((2, 2)))
    curr = torch.zeros((2, 2), requires_grad=True)
    loss, _, _ = clipped_surrogate(curr, curr.detach(), adv[:2], .2)
    loss.backward()
    assert loss.item() == 0
    assert torch.equal(curr.grad, torch.zeros_like(curr))


def test_clip_both_signs_and_distinguish_outside_from_objective_clipping():
    # Positive actions above the ceiling and negative actions below the floor clip;
    # positive actions below the floor and negative above the ceiling still train.
    current = torch.tensor([[1.5, .5, .5, 1.5]]).log().requires_grad_()
    loss, outside, active = clipped_surrogate(current, torch.zeros_like(current),
                                               torch.tensor([[1., -1., 1., -1.]]), .2)
    loss.backward()
    assert loss.item() == pytest.approx(.15)
    assert outside.item() == 1. and active.item() == .5
    torch.testing.assert_close(current.grad, torch.tensor([[0., 0., -.125, .375]]))


def test_affine_rewards_preserve_advantages_and_policy_gradient_to_epsilon():
    original = torch.tensor([[1., 1., 0.], [0., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
    base, z = normalize_rewards(original, 1e-8)
    other, z2 = normalize_rewards(2. * original - 1., 1e-8)
    assert torch.equal(z, z2)
    torch.testing.assert_close(base, other, rtol=2e-8, atol=2e-8)
    def grad(a):
        x = torch.zeros_like(a).requires_grad_()
        loss, _, _ = clipped_surrogate(x, x, a, .2)
        return torch.autograd.grad(loss, x)[0]
    torch.testing.assert_close(grad(base), grad(other), rtol=2e-8, atol=2e-8)


def toy():
    torch.manual_seed(10)
    arch = {'vocab_size': 12, 'max_len': 8, 'dropout': .6, 'width': 8, 'layers': 1, 'heads': 2}
    model = ScratchEncoder(**arch).eval()
    vocab = {'alpha': 2, 'beta': 3}
    meta = {'kind': 'scratch', 'max_len': 8, 'arch': arch}
    rows = ([[2, 3], [3], [2], [2, 2, 3], [3, 3], [2, 3, 3], [3, 2], [3, 3, 2]],
            torch.tensor([0, 1, 0, 1, 1, 0, 1, 0]))
    return model, vocab, meta, rows


def test_detached_old_probs_and_frozen_reference():
    model, _, _, rows = toy()
    ref = frozen_reference(model)
    orig = {k: v.clone() for k, v in ref.state_dict().items()}
    inp = batchize(rows[0])
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    path = model(*inp).log_softmax(-1)
    target = ref(*inp).log_softmax(-1)
    sampled = sample_actions(path, rows[1], 8, 1e-8, torch.Generator().manual_seed(5))
    assert all(not value.requires_grad for value in sampled)
    assert all(torch.equal(a, b) for a, b in zip(sampled, sample_actions(
        path, rows[1], 8, 1e-8, torch.Generator().manual_seed(5))))
    assert not ref.training and all(not p.requires_grad for p in ref.parameters())
    assert torch.equal(path, model(*inp).log_softmax(-1))  # nonzero configured dropout, no stochastic rollout path
    assert exact_kl(path, target).item() == pytest.approx(0.)
    (exact_kl(path, target) - path[:, 0].mean()).backward()
    opt.step()
    assert exact_kl(model(*inp).log_softmax(-1), target).item() > 0.
    assert all(p.grad is None for p in ref.parameters())
    assert all(torch.equal(v, orig[k]) for k, v in ref.state_dict().items())


def test_exact_kl_matches_categorical_formula_and_detaches_target():
    p, q = torch.tensor([[.8, .2]]), torch.tensor([[.4, .6]])
    current, target = p.log().requires_grad_(), q.log().requires_grad_()
    loss = exact_kl(current, target)
    torch.testing.assert_close(loss, (p * (p / q).log()).sum())
    loss.backward()
    assert current.grad is not None and target.grad is None


@pytest.mark.parametrize('method', ['ce', 'grpo-ce'])
def test_resume_and_inference_bundle_match_uninterrupted(tmp_path, method):
    m, vocab, meta, rows = toy()
    conf = json.loads((Path(__file__).parents[1] / 'configs/rft-prespecified.json').read_text())
    conf.update(batch=2, rollout_batches=2, eval_every_rollouts=1)
    full, split = tmp_path / 'full', tmp_path / 'split'
    def launch(out, **kw):
        return rft.run(copy.deepcopy(m), vocab, meta, rows, rows, conf, method, 17, out, **kw)
    one = launch(full)
    paused = launch(split, stop_after=1)
    assert paused['status'] == 'paused' and len(paused['updates']) == 4
    two = launch(split, resume=True)
    assert one['updates'] == two['updates'] and one['milestones'] == two['milestones']
    assert len(two['updates']) == 8 and two['status'] == 'complete'
    state_a, state_b = [torch.load(d / 'resume.pt', weights_only=True) for d in (full, split)]
    for k, v in state_a['model'].items():
        assert torch.equal(v, state_b['model'][k])
    merged, vocab2, meta2 = load_bundle(split / 'rollout-2')
    assert vocab2 == vocab and meta2 == meta
    assert all(torch.equal(v, state_a['model'][k]) for k, v in merged.state_dict().items())
    assert torch.equal(merged(*batchize(rows[0])), load_bundle(full / 'rollout-2')[0](*batchize(rows[0])))
    with pytest.raises(ValueError, match='incomplete'):
        launch(split, resume=True)


def test_fetch_cli_only_requests_train_dev(monkeypatch, tmp_path):
    monkeypatch.setattr(rft, 'fetch_files', lambda path, base, files: path.joinpath('requested').write_text('\n'.join(files)))
    rft.main(['fetch', '--data', str(tmp_path)])
    assert set((tmp_path / 'requested').read_text().splitlines()) == {
        'stsa.fine.train', 'stsa.binary.train', 'stsa.fine.dev', 'stsa.binary.dev'}


def test_schedule_visits_each_example_and_pairs_by_seed():
    seq = [[2]] * 6920
    conf = {'batch': 40, 'rollout_batches': 4}
    schedule = rft.rollout_schedule(seq, conf, 17)
    assert schedule == rft.rollout_schedule(seq, conf, 17)
    assert schedule != rft.rollout_schedule(seq, conf, 29)
    assert sorted(i for rollout in schedule for mb in rollout for i in mb) == list(range(len(seq)))
    assert [len(rollout) for rollout in schedule] == [4] * 42 + [5]
