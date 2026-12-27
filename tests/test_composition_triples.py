import pytest
import torch
from cpu_sentiment.composition_triples import relation_loss,triple_node_ce,plan


def test_relation_true_swapped_same_input_different_pairing():
    grades=torch.tensor([[4,2,1],[4,2,1]])
    # Layout: parent0,parent1,left0,left1,right0,right1; margin is positive-minus-negative.
    margins=torch.tensor([3.,0.,2.,-1.,1.,-2.],requires_grad=True)
    z=torch.stack((torch.zeros_like(margins),margins),dim=1)
    a=relation_loss(z,grades,False,.5);b=relation_loss(z,grades,True,.5)
    assert torch.isfinite(a) and torch.isfinite(b) and not torch.allclose(a,b)
    (a+b).backward();assert torch.isfinite(margins.grad).all()


def test_relation_rejects_grade_mismatch_neutral_difference_and_odd_batches():
    z=torch.zeros(6,2)
    with pytest.raises(ValueError):relation_loss(z,torch.tensor([[4,2,1],[4,1,2]]),True,.5)
    with pytest.raises(ValueError):relation_loss(z,torch.tensor([[2,1,3],[2,1,3]]),False,.5)
    with pytest.raises(ValueError):relation_loss(torch.zeros(3,2),torch.tensor([[4,2,1]]),False,.5)


def test_binary_node_loss_excludes_neutral_and_uses_binary_polarity():
    grades=torch.tensor([[4,2,0],[4,2,0]])
    z=torch.tensor([[0.,4.],[0.,4.],[50.,-50.],[-50.,50.],[4.,0.],[4.,0.]])
    baseline=triple_node_ce(z,grades,0.)
    changed=z.clone();changed[2:4]*=-1
    assert torch.allclose(baseline,triple_node_ce(changed,grades,0.))
    bad=z.clone();bad[:2]*=-1
    assert triple_node_ce(bad,grades,0.)>baseline


def test_batch_plan_is_deterministic_disjoint_and_complete():
    cfg={'blocks_per_batch':8,'roots_per_batch':48}
    p=plan(449,512,6047,cfg);assert p==plan(449,512,6047,cfg) and p!=plan(457,512,6047,cfg)
    assert len(p)==64
    assert sorted(x for batch in p for x in batch['blocks'])==list(range(512))
    roots=[x for batch in p for x in batch['roots']]
    assert len(roots)==len(set(roots))==3072
