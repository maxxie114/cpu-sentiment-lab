import numpy as np,pytest
from scipy import sparse
import readout as r

def test_bag_fold():
    assert r.fold([110,120,110])==r.fold([120,110,110]);assert 0<=r.fold([200])<5
    for ids in [[],[101,110],[103],[30522]]:
        with pytest.raises(ValueError):r.fold(ids)

def test_length_weight_and_repetition():
    u=r.matrix([[104,104,105,106],[104]],107).toarray();np.testing.assert_allclose(u[:,104:],[[1,.5,.5],[1,0,0]])

def test_dense_sparse_equivalence():
    rng=np.random.default_rng(433);x=rng.normal(size=(50,11));x[:,5]=0;y=np.arange(50)%2;v=rng.normal(size=(21,11));a,p=r.ridge(x,y,v);b,q=r.ridge(sparse.csr_matrix(x),y,sparse.csr_matrix(v));np.testing.assert_allclose(a,b,atol=1e-9);assert p==pytest.approx(q)

def test_outside_fit_does_not_change_centering():
    x=np.array([[1.,2.],[3.,4.],[18.,14.],[16.,21.]]);y=np.array([0,1,1,1]);a,p=r.ridge(x,y,x[:1]);b,q=r.ridge(x,y,np.vstack([x[:1],[5000.,9000.]]));assert a[0]==pytest.approx(b[0]) and p==q

def test_tie_and_direction():
    v=r.stats(np.array([0.,1.,-1.,1.]),np.array([0,0,1,1]),np.array([1.,0.,-1.,-1.]));assert v==dict(n=4,correct=2,fixed=2,lost=1,sse=9.)

def test_reject_bad():
    for x in [np.zeros((3,2)),sparse.csr_matrix((3,2))]:
        with pytest.raises(ValueError):r.ridge(x,np.array([0,0,1]),x)
    with pytest.raises(ValueError):r.stats(np.array([np.nan]),np.array([0]),np.array([1.]))
