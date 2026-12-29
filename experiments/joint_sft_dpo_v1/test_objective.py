"""Verify binary DPO against its categorical definition and batch scheduling."""
import importlib.util
from pathlib import Path
import torch
from torch.nn import functional as F

spec = importlib.util.spec_from_file_location('joint_run', Path(__file__).with_name('run.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_binary_dpo_matches_categorical_definition():
    z = torch.tensor([-5., -.4, .2, 3.], requires_grad=True)
    ref = torch.tensor([-3., .6, -.2, 2.])
    labels = torch.tensor([1., 0., 1., 0.])
    y = labels.long()
    lp = F.log_softmax(torch.stack([torch.zeros_like(z), z], -1), -1)
    lr = F.log_softmax(torch.stack([torch.zeros_like(ref), ref], -1), -1)
    row = torch.arange(len(z))
    exact = -F.logsigmoid(.5*((lp[row,y]-lr[row,y])-(lp[row,1-y]-lr[row,1-y])))
    actual = module.dpo_loss(z, ref, labels, .5)
    torch.testing.assert_close(actual, exact)
    actual.sum().backward()
    assert torch.all(z.grad[labels==1]<0) and torch.all(z.grad[labels==0]>0)


def test_reference_equals_policy_has_nonzero_label_gradient():
    z = torch.tensor([8., -8.], requires_grad=True)
    loss = module.dpo_loss(z, z.detach().clone(), torch.tensor([0.,1.]), .5)
    torch.testing.assert_close(loss, torch.full((2,), float(torch.log(torch.tensor(2.)))))
    loss.sum().backward()
    torch.testing.assert_close(z.grad, torch.tensor([.25,-.25]))


def test_schedule_unique_and_reproducible_across_cycle_boundaries():
    a = module.CyclingPools({'pool': list(range(17))}, 123)
    b = module.CyclingPools({'pool': list(range(17))}, 123)
    seen=set()
    for _ in range(100):
        x=a.take('pool',16)
        assert x==b.take('pool',16) and len(set(x))==16
        seen.update(x)
    assert seen==set(range(17))


if __name__ == '__main__':
    test_binary_dpo_matches_categorical_definition()
    test_reference_equals_policy_has_nonzero_label_gradient()
    test_schedule_unique_and_reproducible_across_cycle_boundaries()
    print('3 objective/schedule checks passed')
