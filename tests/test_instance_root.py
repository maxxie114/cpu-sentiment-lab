"""Subprocess tests isolate patched study globals."""
import os
import subprocess
import sys


def run(code):
    r=subprocess.run([sys.executable,'-c',code],env=os.environ.copy(),capture_output=True,text=True)
    assert r.returncode==0,r.stdout+'\n'+r.stderr


def test_instance_invariance_numerical_stability_and_label_independence():
    run('''
import torch
from cpu_sentiment.instance_root import instance_contrastive as loss
x=torch.tensor([[1.,2.,-1.],[-.5,1.,2.],[.3,-1.,1.]],requires_grad=True)
y=torch.tensor([[.8,2.,-.5],[-.2,1.,1.],[.1,-.4,1.]],requires_grad=True)
labels=torch.tensor([0,1,0]);v=loss(x,y,labels); assert torch.isfinite(v) and v.item()>0
perm=torch.tensor([2,0,1]);assert torch.allclose(v,loss(x[perm],y[perm],labels[perm]),atol=1e-6)
assert torch.allclose(v,loss(y,x,labels),atol=1e-6)
assert torch.allclose(v,loss(x,y,1-labels),atol=1e-6)
v.backward();assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()
a=torch.tensor([[1e4,-1e4]],requires_grad=True);b=torch.tensor([[-1e4,1e4]],requires_grad=True)
assert abs(loss(a,b,torch.tensor([1])).item())<1e-6
try:loss(x,y,labels,0)
except ValueError:pass
else:raise AssertionError('zero temperature accepted')
''')


def test_zero_weight_matches_original_two_pass_update():
    run('''
import copy,torch
from torch import nn
from cpu_sentiment import instance_root as s
class Toy(nn.Module):
 def __init__(self):
  super().__init__();self.hidden=nn.Sequential(nn.Linear(3,4),nn.Dropout(.2));self.classifier=nn.Sequential(nn.LayerNorm(4),nn.Dropout(.2),nn.Linear(4,2))
 def forward(self,x):return self.classifier(self.hidden(x))
torch.manual_seed(7);a=Toy();b=copy.deepcopy(a);s.sup.instrument(b)
x=torch.tensor([[1.,2.,3.],[1.,0.,2.],[0.,2.,1.],[1.,-1.,.5]])
y=torch.tensor([0,1,0,1]);anchor=torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
o1=torch.optim.SGD(a.parameters(),lr=.01);o2=torch.optim.SGD(b.parameters(),lr=.01)
torch.manual_seed(101);l1,_=s.sup._original_objective(a(x),a(x),y,anchor,0.);o1.zero_grad();l1.backward();o1.step()
s.core.CFG['supcon_weight']=0.;torch.manual_seed(101);l2,_=s.sup.contrastive_objective(b(x),b(x),y,anchor,0.);o2.zero_grad();l2.backward();o2.step()
assert torch.allclose(l1,l2,atol=1e-7)
for p,q in zip(a.parameters(),b.parameters()):assert torch.allclose(p,q,rtol=0,atol=1e-7)
assert not s.sup._views
''')


def test_same_label_other_examples_remain_negatives_and_overlap_guard():
    run('''
import torch
from pathlib import Path
from types import SimpleNamespace
from cpu_sentiment import instance_root as s
x=torch.tensor([[1.,0.],[1.,0.]])
one=s.instance_contrastive(x,x,torch.tensor([0,0]));two=s.instance_contrastive(x[:1],x[:1],torch.tensor([0]))
assert one>two
q=SimpleNamespace(out=Path('/agent/workspace/recovery/supcon-run/arms/new'),base=Path('/agent/workspace/recovery/candidate'),data=Path('/agent/workspace/recovery/data'))
try:s.input_lock(q)
except ValueError as e:assert 'overlaps' in str(e)
else:raise AssertionError('Prior output path accepted')
''')
