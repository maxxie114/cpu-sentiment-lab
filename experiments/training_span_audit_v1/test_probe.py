import pytest,numpy as np
from scipy import sparse
import span_probe as p

def test_orderless_fold():assert p.fold([201,202,201])==p.fold([201,201,202])

def test_span_length_and_edges():
    q=[tuple(range(6)),(11,12,13,14),(30,31,32,33)];z=[(0,1,2,3),(2,3,4,5),(1,2,3),(12,11,13,14),(11,12,13,14)]
    assert p.exposed(q,z)==p.trie_check(q,z)==({0,1,4},2)

def test_identity_conflict():
    assert p.unique([((1,),0),((1,),0)])=={(1,):0}
    with pytest.raises(ValueError):p.unique([((1,),0),((1,),1)])

def test_matching_exact():
    rows=[(x,)*4 for x in range(7)]+[(8,)*5];labels=[0,1,1,0,1,0,0,1];e={0,1,2,7};d=p.choose(rows,labels,e);u,v=p.independent_choice(rows,labels,e)
    assert (d['matched_block'],d['placebo'])==(u,v) and 7 not in u and len(u)==len(v)==2 and d['purged']==e and d['all']==set() and u.isdisjoint(v)

def test_fit_and_intercept():
    g=np.random.default_rng(34);x=g.integers(0,3,size=(80,10)).astype('f8');y=np.array([0,1]*40);test=g.normal(size=(20,10));q,diag=p.predict(sparse.csr_matrix(x),y,sparse.csr_matrix(test));m=x.mean(0);z=x-m;w=np.linalg.solve(z.T@z+np.eye(10)*np.sum(z*z)/1024,z.T@(2*y-1));np.testing.assert_allclose(q,(test-m)@w,atol=1e-8)

def test_count_weight():
    x=p.counts([(105,105,106,107)]);np.testing.assert_array_equal(x.toarray()[0,105:108],[1.,.5,.5])

def test_compare():assert p.compare(np.array([1.,0.,-1.]),np.array([0.,1.,1.]),np.array([1,0,1]))==dict(fixed=2,lost=1)

def test_repeated_id_canonical_per_coordinate():
    x=p.counts([(105,105,106,107),(110,113,110,113),(108,110,110,112)])
    assert x.has_canonical_format and x.nnz==8 and x.multiply(x).sum()==np.dot(x.data,x.data)==5.

def test_uncanonical_rejected():
    bad=sparse.csr_matrix((np.array([1.,1.,1.]),np.array([1,1,2]),np.array([0,2,3])),shape=(2,4))
    with pytest.raises(ValueError,match='uncoalesced'):p.predict(bad,np.array([0,1]),bad)
