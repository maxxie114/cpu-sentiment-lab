"""Offline round-one development and model boundary tests."""
import numpy as np
import pytest
import torch

from cpu_sentiment.research_imdb import cleaned,metrics,key,read_train,split_groups,tokens,vec_for,scaler,weight
from cpu_sentiment.research_hybrid import HybridReview,pack,sequence


def test_normalization_and_negation():
    assert key(' Cool&nbsp;<br /> MOVIE ') == key('cool movie')
    assert cleaned('I can’t.')=="i can't."
    assert tokens('not fun at all, but well acted.',True)==['not','NEG_fun','NEG_at','NEG_all',',','but','well','acted','.']


def test_group_split_no_exact_duplicates_even_when_conflicting():
    t=[f'review number {i}' for i in range(50)]+['Review number 25 <br />']
    y=np.arange(len(t))%2
    t0,t1,a=split_groups(t,y,dict(split_salt='fixture',buckets=10,dev_buckets=5))
    assert set(t0)|set(t1)==set(range(len(t)))
    assert not set(map(lambda i:key(t[i]),t0))&set(map(lambda i:key(t[i]),t1))
    assert a['duplicate_groups']==1 and a['conflicting_groups']==1


def test_training_reader_rejects_test_and_changed_content(tmp_path):
    p=tmp_path/'test-00000-of-00001.parquet';p.write_bytes(b'invalid')
    with pytest.raises(ValueError,match='training shard'):read_train(p)
    p=p.rename(tmp_path/'train-00000-of-00001.parquet')
    with pytest.raises(ValueError,match='training shard'):read_train(p)


def test_sparse_weight_inference_and_network_empty_inputs():
    texts=['quite good movie','quite good film','quite bad film','quite bad movie']
    y=np.array([1,1,0,0]); v=vec_for('nbneg',1000); tr=v.fit_transform(texts)
    s=scaler(tr,y,'nbneg'); x=weight(tr,s,'nbneg')
    assert np.isfinite(x.data).all(); assert metrics(y,[3.,2.,-1.,4.])['correct']==3
    z=weight(v.transform(['','nonexistent']),s,'nbneg'); seq=np.array([sequence(t,{},8) for t in ['','nonexistent']],dtype=np.int32)
    for mode in ('sparse','hybrid'):
        m=HybridReview(x.shape[1],4,dict(lexical_dim=3,channel_dim=4,dropout=.1),mode)
        assert torch.isfinite(m(*pack(z,seq,np.array([0,1])))).all()
        t=np.array([sequence(w,{},8) for w in texts],dtype=np.int32)
        opt=torch.optim.Adagrad(m.lexical.parameters(),lr=.1)
        m(*pack(x,t,np.arange(4))).sum().backward(); opt.step()


def test_sequence_preserves_first_last_and_marker():
    z=sequence('a b c d e f g h',{'a':3,'h':4},5)
    assert z==[3,1,2,1,4]


def test_pseudo_selection_is_balanced_and_can_decline():
    from cpu_sentiment.research_pseudo import indices
    cfg=dict(min_abs_margin=1.0,max_per_class=2,min_per_class=2)
    p=np.array([-3.,-.9,1.5,2.1,4.5,-2.5,-2.2])
    assert indices(p,cfg).tolist()==[0,5,4,3]
    assert indices(p[:5],cfg) is None


def test_ordinal_head_and_targets_are_monotone():
    from cpu_sentiment.research_ordinal import OrdinalHead,ordinal_targets
    assert ordinal_targets(torch.tensor([0,2,4])).tolist()==[[0.,0.,0.,0.],[1.,1.,0.,0.],[1.,1.,1.,1.]]
    head=OrdinalHead(4)
    logits=head(torch.randn(2,4,4),torch.tensor([[1,1,0,0],[1,1,1,0]],dtype=torch.bool))
    assert torch.all(logits[:,1:]<logits[:,:-1])


def test_grouped_uncertainty_is_fixed_and_prediction_pairing_is_preserved():
    from cpu_sentiment.research_evaluate import grouped_delta
    y=np.array([1,1,0,0]); p=np.array([1,1,-2,3]); q=np.array([-1,-1,-2,-3]); g=np.array([0,0,1,2]); r=grouped_delta(y,p,q,g,7,50)
    assert r==grouped_delta(y,p,q,g,7,50) and r['groups']==3
    assert r['delta']==.25 and r['only_a_correct']==2 and r['only_b_correct']==1


def test_surface_pair_preserves_negation_and_uses_symmetric_gradients():
    from cpu_sentiment.research_surface import detokenize,sym_kl
    assert detokenize('It does n\'t work , really -LRB- at all -RRB- .')=="It doesn't work, really (at all)."
    x=torch.tensor([[1.,0.]],requires_grad=True); y=torch.tensor([[0.,1.]],requires_grad=True)
    loss=sym_kl(x,y); assert loss.item()>0
    loss.backward(); assert x.grad.abs().sum()>0 and y.grad.abs().sum()>0


def test_crossfit_groups_never_separate_exact_duplicates():
    from cpu_sentiment.research_neural_oof import folds_for
    a=folds_for(['great movie',' Great movie <br/>','bad movie'],'fixed',3)
    assert a[0]==a[1] and np.array_equal(a,folds_for(['great movie',' Great movie <br/>','bad movie'],'fixed',3))


def test_uci_reader_uses_yelp_member_only(tmp_path):
    from zipfile import ZipFile
    from cpu_sentiment.research_yelp import read_member
    p=tmp_path/'test.zip'
    with ZipFile(p,'w') as z:
        z.writestr('sentiment labelled sentences/yelp_labelled.txt','great\t1\nawful\t0\n')
        z.writestr('sentiment labelled sentences/imdb_labelled.txt','not used')
    a,d=read_member(p,dict(archive_member='sentiment labelled sentences/yelp_labelled.txt',n=2,class_counts=[1,1]))
    assert [r.label for r in a]==[1,0] and len(d)==64


def test_alternate_teacher_diagnostic_separates_disagreement_from_deployable_accuracy():
    from cpu_sentiment.data import Row
    from cpu_sentiment.research_teacher_pilot import examine
    r=[Row(str(i),'fixture',y) for i,y in enumerate([0,0,1,1])]
    out=examine(r,np.array([-4,2,3,4]),np.array([-1,-4,3,-2]),dict(ensemble_fractions=[.3,.5]))
    assert out['primary']['correct']==3 and out['alternate']['correct']==3
    assert out['alternate_only_correct']==out['primary_only_correct']==1
    assert out['blends'][1]['correct']==4
