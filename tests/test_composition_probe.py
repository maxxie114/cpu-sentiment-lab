import torch
from torch import nn
from cpu_sentiment.composition_probe import score


def test_train_relation_probe_counts_both_pairings():
    class Toy(nn.Module):
        def forward(self,ids,mask):
            x=ids[:,0].float();return torch.stack((torch.zeros_like(x),x),dim=1)
    parents=[([4],4),([1],4)];left=[([3],2),([1],2)];right=[([2],1),([1],1)]
    out=score(Toy(),parents,left,right,{'triples_per_batch':16,'relation_margin':.5})
    assert out['true']['n']==out['swapped']['n']==2
    assert 0<=out['true']['fraction_sign_satisfied']<=1 and 0<=out['swapped']['fraction_sign_satisfied']<=1
