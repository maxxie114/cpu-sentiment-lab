from collections import Counter

import pytest
import torch
import torch.nn.functional as F

from cpu_sentiment.repr_model import FeatureHead
from paired_core import objective, paired_pass, SEEDS


@pytest.mark.parametrize('seed', SEEDS)
def test_exact_coverage_and_no_auxiliary_repetition(seed):
    gold=[([1]*(3+i%62),i%2) for i in range(66215)]
    lengths=[8+i%57 for i in range(8534)]
    all_views=Counter()
    for ep in range(1,8):
        plan=paired_pass(gold,lengths,seed,ep)
        assert len(plan)==690 and all(len(v)==12 for _,v in plan)
        assert sorted(i for b,_ in plan for i in b)==list(range(len(gold)))
        views=[i for _,v in plan for i in v]
        assert len(set(views))==len(views)==8280
        all_views.update(views)
    assert len(all_views)==len(lengths) and set(all_views.values())=={6,7}


def fixture():
    torch.manual_seed(73)
    cfg={'logit_weight':.42,'temperature':2.5,'teacher_margin_cap':5.,'smoothing':.035}
    x=torch.randn(15,2,requires_grad=True)
    return [x,torch.randn(15,5,8),torch.randn(15,5,8),torch.ones(15,5,dtype=torch.bool),
            FeatureHead(8,4),torch.tensor([1,0,0]),torch.randn(15,2),torch.randn(15,5,2,4),torch.tensor(.5),cfg]


def test_identical_targets_have_identical_objective_before_annealing():
    a=fixture()
    vals=[objective(*a,arm,0) for arm in ('replay','edit','anneal')]
    assert vals[0]==vals[1]==vals[2]
    vals[1].backward()
    assert a[0].grad[3:].abs().sum()>0


def test_annealed_end_is_gold_ce_only():
    a=fixture();loss=objective(*a,'anneal',4829)
    assert loss==F.cross_entropy(a[0][:3],a[5],label_smoothing=.035)
    loss.backward();assert a[0].grad[3:].abs().sum()==0


def test_no_synthetic_gold_or_gradients_into_teacher():
    a=fixture();a[5]=torch.zeros(15,dtype=torch.long)
    with pytest.raises(ValueError,match='boundary'):objective(*a,'edit',7)
    a=fixture();a[6].requires_grad_()
    with pytest.raises(ValueError,match='detached'):objective(*a,'edit',7)
    a=fixture();a[7][0,0,0,0]=float('nan')
    with pytest.raises(ValueError,match='nonfinite'):objective(*a,'edit',7)
