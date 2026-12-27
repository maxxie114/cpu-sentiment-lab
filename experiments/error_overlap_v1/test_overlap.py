import numpy as np,pytest
import overlap as o
@pytest.mark.parametrize('seed',[24,65,66])
def test_independent_sets(seed):
    rng=np.random.default_rng(seed);e={k:rng.random(122)<.3 for k in o.ALL}
    for k in o.ALL:e[k][:6]=True;e[k][6:9]=False
    assert o.cross(e)==o.independent(e)

def test_two_extremes_and_unanimous():
    e={k:np.array([True,k in o.OLD,False]) for k in o.ALL};r=o.cross(e);assert r==o.independent(e)
    assert r['persistent']==2 and r['persistent_any_unanimous']==1 and r['persistent_none_fresh']==1 and r['grid']==[[1,0,0],[0,0,0],[1,0,1]]

def test_noninteger_rejected():
    for x in [[True,1],[0.,1.],[0,-1]]:
        with pytest.raises(ValueError):o.binary(x,2)

def test_no_duplicate_triad():
    with pytest.raises(ValueError):o.triad({},('a','a','b'))
