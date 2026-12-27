import numpy as np
import pytest

import paired_analysis as a


def toy():
    return {f'{s}-{arm}':([0,0,0,0] if arm=='replay' else [1,1,0,0]) for arm in a.ARMS for s in a.SEEDS}


def test_paired_direction_ties_and_group_weighting():
    result=a.estimates(['a','a','b','c'],[1,1,0,0],toy(),draws=301)
    diff=result['contrasts']['edit_minus_replay']
    assert result['groups']==3 and diff['mean']==.5 and diff['seed_sd']==0
    assert all(r['corrected']==2 and r['newly_wrong']==0 for r in diff['by_seed'])
    assert result['contrasts']['anneal_minus_edit']['descriptive_percentile_95']==[0.,0.]
    rng=np.random.default_rng(a.RNG);x=[]
    for _ in range(301):
        draws=rng.integers(3,size=3).tolist();n=draws.count(0);x.append(2*n/(3+n))
    assert diff['descriptive_percentile_95']==np.quantile(x,[.025,.975]).tolist()


def test_each_seed_has_equal_weight_and_no_seed_selection():
    pred=toy();pred['503-edit']=[0,0,1,1]
    r=a.estimates(['a','b','c','d'],[1,1,0,0],pred,draws=30)
    assert r['contrasts']['edit_minus_replay']['mean']==pytest.approx(1/6)
    assert r['contrasts']['anneal_minus_edit']['mean']==pytest.approx(1/3)


@pytest.mark.parametrize('bad',[False,True,0.,1.,-1,2,'0'])
def test_bad_prediction(bad):
    p=toy();p['521-anneal'][0]=bad
    with pytest.raises(ValueError,match='non-integer'):a.estimates(list('abcd'),[0]*4,p,draws=10)


def test_incomplete_or_misaligned_rows_fail():
    p=toy();p.pop('509-edit')
    with pytest.raises(ValueError,match='inventory'):a.estimates(list('abcd'),[0]*4,p,draws=1)
    arms={k:dict(steps=5082,endpoint='hash') for k in toy()}
    caches={k:dict(n=872,endpoint='hash',rows='wrong',name=k) for k in toy()}
    with pytest.raises(ValueError,match='drift'):
        a.bound_report(dict(arms=arms,original_test_opened=False),'known',['a']*872,[1]*872,caches)
