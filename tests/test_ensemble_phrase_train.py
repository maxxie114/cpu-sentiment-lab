import re
import torch
from cpu_sentiment import ensemble_phrase_train as m


def test_fixed_hashes_and_prior_control_identity():
    for name in ('OLD_FREEZE','MIX_HASH','MIX_META','CACHE_SOURCE'):
        assert re.fullmatch(r'[0-9a-f]{64}',getattr(m,name)),name


def test_mixture_target_graph_matches_prior_teacher_control_graph():
    cfg={'gold_target_margin':5.,'temperature':2.5,'teacher_margin_cap':5.}
    labels=torch.tensor([0,1]);target=torch.tensor([[1.,-1.],[-.5,.5]])
    a=torch.tensor([[.2,-.3],[-.1,.4]],requires_grad=True)
    b=a.detach().clone().requires_grad_()
    gold,teach=m.prior.target_losses(a,labels,target,cfg)
    old=0.0*gold+1.0*teach
    new,_,_=m.mixture_phrase_loss(b,labels,target,cfg)
    old.backward();new.backward()
    assert torch.equal(old,new) and torch.equal(a.grad,b.grad)
