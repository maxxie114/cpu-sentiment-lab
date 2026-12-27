import pytest
import torch
from cpu_sentiment.supcon_within import within_rank,effective


def test_class_centering_invariant_to_per_class_translation():
    z=torch.tensor([[1.,2.,3.],[2.,1.,3.],[0.,4.,3.],[7.,1.,2.],[8.,3.,2.],[9.,1.,2.]])
    y=torch.tensor([0,0,0,1,1,1]);a=within_rank(z,y)
    shifts=torch.where(y[:,None]==0,torch.tensor([10.,-8.,2.]),torch.tensor([-3.,9.,-5.]))
    b=within_rank(z+shifts,y)
    assert abs(a['pooled_class_centered_effective_rank']-b['pooled_class_centered_effective_rank'])<1e-5
    assert all(abs(x-v)<1e-5 for x,v in zip(a['per_class_effective_rank'],b['per_class_effective_rank']))


def test_effective_rank_rejects_zero_variance():
    with pytest.raises(ValueError):effective(torch.zeros(3,4))
