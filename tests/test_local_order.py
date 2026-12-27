import numpy as np
import torch

from cpu_sentiment.local_order_model import LocalOrderTransformer, neighborhood_features
from cpu_sentiment.repr_model import WordPieceTransformer
from cpu_sentiment.research_local_order import interval, plan, select


def test_symmetric_is_reflection_invariant_and_signed_flips():
    x=torch.arange(15,dtype=torch.float32).reshape(1,5,3)
    mask=torch.ones(1,5,dtype=torch.bool)
    s=neighborhood_features(x,mask,False)
    ss=neighborhood_features(x.flip(1),mask,False).flip(1)
    assert torch.equal(s,ss)
    s=neighborhood_features(x,mask,True)
    ss=neighborhood_features(x.flip(1),mask,True).flip(1)
    assert torch.equal(s[:,:,[0,1,2,3,4,5,9,10,11]],ss[:,:,[0,1,2,3,4,5,9,10,11]])
    assert torch.equal(s[:,:,[6,7,8,12,13,14]],-ss[:,:,[6,7,8,12,13,14]])


def test_padding_and_empty_windows_safe():
    x=torch.randn(1,5,4); mask=torch.tensor([[True,True,False,False,False]])
    y=neighborhood_features(x,mask,True)
    x[:,2:]=1e9
    assert torch.equal(y[:,:2],neighborhood_features(x,mask,True)[:,:2])
    assert torch.isfinite(neighborhood_features(x[:,:1],mask[:,:1],True)).all()
    assert neighborhood_features(x[:,:1],mask[:,:1],True).shape==(1,1,20)


def test_both_adapters_match_base_at_initialization_and_parameter_counts():
    a=dict(vocab_size=120,width=16,layers=2,heads=2,max_len=12,dropout=.12)
    base=WordPieceTransformer(**a).eval()
    ids=torch.tensor([[101,7,5,1,102],[101,4,102,0,0]])
    mask=ids!=0
    for name in ('symmetric','signed'):
        m=LocalOrderTransformer(**a,order=name,adapter_width=4).eval()
        m.load_state_dict(base.state_dict(),strict=False)
        with torch.no_grad():torch.testing.assert_close(m(ids,mask),base(ids,mask),rtol=0,atol=0)
        assert sum(v.numel() for n,v in m.named_parameters() if n.startswith('local_'))==388


def test_lock_determinism_and_selection():
    conf={'batch_pairs':3,'roots_per_step':4}
    args=(123,1,20,8,conf)
    a=list(plan(*args)); b=list(plan(*args))
    for (pi,ri),(pj,rj) in zip(a,b):
        assert np.array_equal(pi,pj) and np.array_equal(ri,rj)
    assert len(np.unique(np.concatenate([x[1] for x in a])))==12
    r=[{'internal':{'accuracy':.8,'ce':.5},'seed':1},{'internal':{'accuracy':.8,'ce':.4},'seed':2}]
    assert select(r)['seed']==2
    z=interval(np.zeros((3,3)),['a','b','b'],100,234)
    assert z['groups']==2 and z['mean_pp']==z['low_pp']==z['high_pp']==0


def test_adapter_weight_is_used_and_pad_contents_cannot_change_real_logits():
    a=dict(vocab_size=120,width=16,layers=2,heads=2,max_len=12,dropout=.12)
    m=LocalOrderTransformer(**a,order='signed',adapter_width=4).eval()
    ids=torch.tensor([[101,2,6,102,0,0],[101,8,3,4,9,102]])
    mask=ids!=0
    with torch.no_grad():
        initial=m(ids,mask).clone()
        torch.nn.init.normal_(m.local_out.weight,std=.35)
        y=m(ids,mask)
        changed=ids.clone();changed[~mask]=7
        torch.testing.assert_close(y,m(changed,mask),rtol=0,atol=0)
        assert not torch.equal(y,initial)
