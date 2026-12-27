import re
import pytest
import torch
from cpu_sentiment import phrase_target_train as m


def test_all_pinned_digests_are_full_sha256():
    for name in ('CONFIG_HASH','PHRASE_SOURCE','SELECTION_AUDIT','SELECTION_HASH','TEACHER_HASH','TEACHER_META','ROOTS_HASH','ANCHOR_HASH','COMPOSITION_FREEZE','PRIOR_FREEZE'):
        assert re.fullmatch(r'[0-9a-f]{64}',getattr(m,name)),name


def test_gold_margin_targets_and_teacher_targets_use_same_kl():
    cfg={'gold_target_margin':5.,'temperature':2.5,'teacher_margin_cap':5.}
    logits=torch.tensor([[0.,0.],[.3,-.1]],requires_grad=True);labels=torch.tensor([1,0])
    teacher=torch.tensor([[-2.5,2.5],[2.5,-2.5]])
    g,t=m.target_losses(logits,labels,teacher,cfg)
    assert torch.allclose(g,t,atol=1e-7)
    (g+t).backward();assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):m.target_losses(logits,torch.tensor([2,0]),teacher,cfg)


def test_batch_plans_are_paired_complete_and_nonoverlapping():
    cfg={'phrases_per_batch':32,'roots_per_batch':48}
    a=m.plan(461,1206,6047,cfg);b=m.plan(461,1206,6047,cfg)
    assert a==b and len(a)==38 and a!=m.plan(467,1206,6047,cfg)
    assert sorted(x for batch in a for x in batch['phrases'])==list(range(1206))
    roots=[x for batch in a for x in batch['roots']]
    assert len(roots)==len(set(roots))==38*48
