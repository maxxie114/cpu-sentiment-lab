import torch
from cpu_sentiment.supcon_geometry import summary


def test_geometry_summary_class_swap_and_finite():
    z=torch.tensor([[1.,0.,0.],[.9,.1,0.],[0.,1.,.1],[0.,.9,.2]])
    y=torch.tensor([0,0,1,1]);a=summary(z,y);b=summary(z,1-y)
    assert a['n']==4 and a['representation_width']==3
    assert abs(a['between_class_cosine']-b['between_class_cosine'])<1e-6
    assert abs(a['within_class_cosine'][0]-b['within_class_cosine'][1])<1e-6
    assert 1.0<=a['centered_variance_effective_rank']<=3.01
