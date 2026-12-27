import pytest
import torch
from cpu_sentiment.research_weight_path import blend


def test_weight_path_endpoints_and_discrete_constraints():
    a={'w':torch.tensor([1.,2.]), 'i':torch.tensor([1])}
    b={'w':torch.tensor([3.,4.]), 'i':torch.tensor([1])}
    assert torch.equal(blend(a,b,0)['w'],a['w']) and torch.equal(blend(a,b,1)['w'],b['w'])
    assert torch.equal(blend(a,b,.25)['w'],torch.tensor([1.5,2.5]))
    with pytest.raises(ValueError):blend(a,{'w':b['w'],'i':torch.tensor([2])},.5)
