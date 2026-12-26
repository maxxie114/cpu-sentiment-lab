"""Offline checks for the exploratory feature matching gate and loss."""
import pytest
import torch

from cpu_sentiment.repr_refine import CenteredHead,evidence


def test_prediagnostic_gate_accepts_trivial_means_not_ordinary_alignment():
    assert evidence(.19,.07)[0]
    assert evidence(.28,.24)[0]
    assert not evidence(.43,.40)[0]
    assert not evidence(.37,.05)[0]
    assert evidence(.19,.07)[1]==pytest.approx(.81/.93)


def test_centered_head_standardizes_with_std_floor_and_masks_padding():
    h=CenteredHead(2,2,torch.tensor([[1.,-1.],[0.,2.]]),torch.tensor([[0.,.05],[.3,2.]]))
    assert torch.equal(h.std,torch.tensor([[.1,.1],[.3,2.]]))
    with torch.no_grad():
        h.intermediate.weight.copy_(torch.eye(2)); h.last.weight.copy_(torch.eye(2))
    m=torch.tensor([[[3.,4.],[1.,3.]]],requires_grad=True)
    l=torch.tensor([[[1.,3.],[1.,3.]]],requires_grad=True)
    t=torch.stack((m.detach(),l.detach()),2)
    mask=torch.tensor([[True,False]])
    assert h(m,l,t,mask).item()==pytest.approx(0.,abs=1e-6)
    t[:,1]=1e4
    assert h(m,l,t,mask).item()==pytest.approx(0.,abs=1e-6)
    t[:,0]=torch.tensor([[4.,-6.],[0.,-5.]])
    loss=h(m,l,t,mask); assert loss.item()>0
    loss.backward(); assert m.grad[0,1].abs().sum().item()==0 and l.grad[0,1].abs().sum().item()==0
