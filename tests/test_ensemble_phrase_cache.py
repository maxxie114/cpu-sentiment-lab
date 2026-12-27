import pytest
import torch
from cpu_sentiment.ensemble_phrase_cache import mixture_logits


def test_equal_sources_recover_capped_target_distribution():
    z=torch.tensor([[1.,3.],[-100.,100.],[4.,-3.]])
    m=mixture_logits([z,z,z,z]);actual=torch.softmax(m.double()/2.5,1)[:,1]
    expected=torch.sigmoid((z[:,1].double()-z[:,0].double()).clamp(-5,5)/2.5)
    assert torch.allclose(actual,expected,atol=1e-7,rtol=0)


def test_probability_mixture_is_permutation_invariant_and_finite():
    values=[torch.tensor([[0.,1.],[.2,-.1]])*x for x in (1.,2.,3.,4.)]
    a=mixture_logits(values);b=mixture_logits(list(reversed(values)))
    assert torch.isfinite(a).all() and torch.allclose(a,b,atol=1e-7)
    with pytest.raises(ValueError):mixture_logits(values[:3])
