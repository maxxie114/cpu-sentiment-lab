import torch
from cpu_sentiment.rdrop_continuation import symmetric_kl, objective


def test_symmetric_kl_zero_for_identical_predictions():
    x=torch.tensor([[1.0,-0.2],[0.3,1.1]],requires_grad=True)
    assert abs(symmetric_kl(x,x).item())<1e-7


def test_symmetric_kl_is_symmetric_and_finite():
    x=torch.tensor([[2.0,-1.0],[-0.5,0.2]],requires_grad=True)
    y=torch.tensor([[-0.3,0.8],[0.7,-1.2]],requires_grad=True)
    a=symmetric_kl(x,y);b=symmetric_kl(y,x)
    assert torch.allclose(a,b) and a.item()>0
    a.backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()


def test_objective_adds_only_predeclared_consistency_term():
    x=torch.tensor([[1.0,0.2],[0.2,0.7]],requires_grad=True)
    y=torch.tensor([[0.3,0.5],[0.6,0.1]],requires_grad=True)
    labels=torch.tensor([0,1]);anchor=torch.tensor([[1.0,0.3],[0.1,1.2]])
    control,kl=objective(x,y,labels,anchor,0.0)
    treatment,other=objective(x,y,labels,anchor,0.5)
    assert torch.allclose(kl,other)
    assert torch.allclose(treatment-control,0.5*kl)
