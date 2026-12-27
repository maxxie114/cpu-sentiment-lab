"""Synthetic CPU tests of the feature intervention; no real split or weights."""
import numpy as np
import torch
import pytest
import feature_diagnostic as fd
from context_target import ContextData,ContextEngine,ContextLayout,adjusted
from test_engine import toy,check_same,advance
import engine as e


def small():
    cfg,data,l,p=toy();cfg['arch']['layers']=3
    shift=torch.zeros(256,6);shift[104:,0]=.5
    return cfg,data,l,p,shift


def test_id_only_baseline_and_privileged_sign():
    ref=np.zeros((512,2,2));ref[2*110]=[[-1,0],[-1,0]];ref[2*110+1]=[[0,1],[0,1]]
    z=np.array([[[0.,1.],[0.,1.]]]);r=fd.compare(z,np.array([110]),np.array([1]),np.array([3]),ref)
    assert r[0,1,0]==pytest.approx(2**-.5) and r[0,2,0]==1
    with pytest.raises(ValueError,match='mixed'):fd.compare(z,np.array([110]),np.array([1]),np.array([1,2]),ref)


def test_unseen_type_falls_back_to_global():
    ref=np.zeros((512,2,2));ref[221]=np.eye(2);z=np.eye(2)[None]
    check=fd.compare(z,np.array([111]),np.array([0]),np.array([3]),ref)
    np.testing.assert_allclose(check[0],1.)


def test_little_endian_fold_ignores_array_dtype():
    x=np.array([101,196,102]);assert fd.fold(x)==fd.fold(x.astype('>i4'))==fd.fold(x.tolist())
    assert 0<=fd.fold(x)<5


def test_aggregation_matches_slow_reference():
    rng=np.random.default_rng(911);ids=rng.integers(0,190,500);z=fd.normalize(rng.normal(size=(500,2,8)).astype('f'))
    got=np.zeros((190,2,8));want=got.copy();fd.add(got,ids,z)
    for j,v in zip(ids,z):want[j]+=v
    np.testing.assert_allclose(got,want,rtol=1e-12,atol=1e-12)


def test_exact_shrinkage_and_bound():
    n=np.array([0,1,16,32,1000]);z=np.zeros((5,2,2));z[:,:,0]=n[:,None]
    result=fd.shrink(z,n);np.testing.assert_allclose(result[:,0,0],.9*n/(n+16),rtol=1e-6)
    assert np.linalg.norm(result,axis=-1).max()<.9
    z[2,1,0]=36
    with pytest.raises(ValueError,match='bound'):fd.shrink(z,n)


def test_content_only_exact_formula_and_no_input_mutation():
    ids=torch.tensor([[101,110,102,0],[101,110,111,102]]);mask=ids!=0
    z=torch.tensor([3.,4.]).repeat(2,4,2,1);before=z.clone();shift=torch.zeros((256,2));shift[110]=torch.tensor([.2,.4])
    q=adjusted(ids,mask,z,shift);assert torch.equal(z,before) and not q.requires_grad
    assert torch.equal(q[:,:,1],z[:,:,1]);assert torch.equal(q[ids!=110],z[ids!=110])
    torch.testing.assert_close(q[:,1,0,:],torch.full((2,2),.4))
    z[1,1,0,:]=0;assert torch.count_nonzero(adjusted(ids,mask,z,shift)[1,1,0,:])==0


def test_no_teacher_gradient_or_bad_mask():
    ids=torch.tensor([[101,111,102]]);mask=ids!=0;z=torch.ones((1,3,2,6));delta=torch.zeros(256,6)
    with pytest.raises(ValueError,match='mask'):adjusted(ids,~mask,z,delta)
    with pytest.raises(ValueError,match='type'):adjusted(ids,mask,z.requires_grad_(),delta)
    with pytest.raises(ValueError,match='index'):adjusted(ids,mask,z.detach(),delta[:109])


def test_only_selected_tensor_varies_in_clean_replay():
    cfg,data,l,p,q=small();other=ContextData(data,q);main,views=p[0]
    a=data.expand(main,views,'replay');b=other.expand(main,views,'replay')
    assert all(torch.equal(x,y) for x,y in zip(a[:4],b[:4]))
    assert torch.equal(a[4][:,:,1],b[4][:,:,1]) and not torch.equal(a[4][:,:,0],b[4][:,:,0])
    assert torch.equal(a[4][:,0],b[4][:,0]) and not torch.equal(a[4][len(main):],b[4][len(main):])
    with pytest.raises(ValueError):other.expand(main,views,'edit')


@pytest.mark.parametrize('seed',[503,509,521])
def test_common_initialization_zero_shift_identity_and_changed_outcome(seed):
    cfg,data,l,p,q=small();base=e.Engine(cfg,l,seed,'replay');advance(base,data,p,l.total);ref=base.snapshot('x')
    sham=ContextEngine(cfg,l,seed,base.start);advance(sham,ContextData(data,torch.zeros_like(q)),p,l.total)
    check_same(ref,sham.snapshot('x'))
    arm=ContextEngine(cfg,l,seed,base.start);advance(arm,ContextData(data,q),p,l.total)
    assert arm.trace==base.trace and e.module_hash(arm.student.state_dict())!=e.module_hash(base.student.state_dict())
    assert torch.equal(torch.get_rng_state(),ref['rng'])


def test_guards_bad_table_and_untreated_input():
    cfg,data,l,p,q=small();base=e.Engine(cfg,l,503,'replay');m=ContextEngine(cfg,l,503,base.start)
    with pytest.raises(ValueError,match='missing'):m.update(data,p[0])
    for i,x in [(101,.2),(102,.2),(0,.1),(105,1.),(120,float('nan'))]:
        bad=q.clone();bad[i,0]=x
        with pytest.raises(ValueError,match='unsafe'):ContextData(data,bad)


def test_schedule_reduces_storage_but_not_updates_or_pair_checks():
    original=e.Layout();new=ContextLayout()
    assert new.total==original.total==5082 and len(new.boundaries)==18
    assert all(n in original.boundaries for n in new.boundaries)
    assert new.boundaries[:4]==[230,690,920,1380] and new.boundaries[-5:]==[4830,4893,4956,5019,5082]
    assert max(b-a for a,b in zip([0]+new.boundaries,new.boundaries))==460


def test_aggregate_pooling_matches_clean_positions_no_label_use():
    x=np.array([[101,105,102,0],[101,105,107,102],[101,106,102,0]])
    lens=np.array([3,4,3]);folds=np.array([0,1,2]);root=np.array([True,False,True]);rng=np.random.default_rng(94)
    z=rng.normal(size=(10,2,96)).astype('f2');logits=rng.normal(size=(3,2));data=(x,lens,folds,root,[(0,3,z,logits)])
    total,count=fd.pooling(data);assert count.sum()==4 and count[105]==2 and count[101]==0 and count[102]==0
    np.testing.assert_allclose(total[105],fd.normalize(z.astype('f'))[[1,4]].astype('d').sum(axis=0))
    logits[:]*=-1;t2,c2=fd.pooling(data);np.testing.assert_array_equal(total,t2);np.testing.assert_array_equal(count,c2)
