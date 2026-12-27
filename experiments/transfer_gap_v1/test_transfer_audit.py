import numpy as np
import pytest

from lengths import bound
from signal_audit import counts, stat, verify
from root_contrast import schedule, sigmoid, T
from phase_audit import describe
from context_coverage import coverage


def test_bound_includes_equal_inputs():
    assert bound([[2],[3]],[[2],[3]])['direct_max_pp']==0
    assert bound([[2],[3]],[[2],[5]])['direct_max_pp']==50
    with pytest.raises(ValueError):bound([],[])
    with pytest.raises(ValueError):bound([[1]],[])


def test_embedding_not_counted_as_block():
    for a,b in [('distilbert.embeddings.word_embeddings.weight','distilbert.transformer.layer.3.lin.weight'),('tokens.weight','layers.0.linear2.weight')]:
        r=counts({a:dict(shape=[10,3]),b:dict(shape=[3,5]),'out':dict(shape=[2]),'__metadata__':{}})
        assert (r['total'],r['word_embeddings'],r['encoder_blocks'],r['other'])==(47,30,15,2)


def test_clipping_vs_boundary_and_ties():
    v=stat([-6,-5,0,5,6],[0,1,0,1,0])
    assert v['above_cap']==2 and v['at_cap_or_above']==4
    assert v['teacher_gold_disagreement']==2 and v['above_cap_disagree_gold']==1
    assert v['above_cap_agree_gold']==1
    assert 'teacher_gold_disagreement' not in stat([2])


@pytest.mark.parametrize('x',[[1,np.nan],[],[np.inf],[[1,2]]])
def test_bad_stats(x):
    with pytest.raises(ValueError):stat(x)
    with pytest.raises(ValueError):describe(x)


def test_reject_wrong_pin_and_link(tmp_path):
    p=tmp_path/'a';p.write_text('a');q=tmp_path/'link';q.symlink_to(p)
    with pytest.raises(ValueError):verify(p,'incorrect')
    with pytest.raises(ValueError):verify(q,'incorrect')


def test_clipping_frequency_not_at_threshold():
    assert describe([.1,1.,1.01])['above_one']==1
    with pytest.raises(ValueError):describe([-.01])


def test_context_coverage_excludes_padding_and_special_tokens():
    counts=np.zeros(200,dtype=int);counts[111]=6
    v=coverage(counts,[[101,111,102],[101,120,111,120,102]])
    assert v['dev_token_occurrences']==4 and v['dev_types']==2
    assert v['dev_types_without_train_context']==v['rows_with_context_unseen_piece']==1
    assert v['dev_token_occurrences_without_train_context']==2
    with pytest.raises(ValueError):coverage(counts,[[101,211,102]])


def test_ordered_and_permuted_targets():
    m=np.array([2.,7.,8.,9.,-3.,-9.,-8.,-7.,0.,0.]);y=np.array([1,1,1,1,0,0,0,0,1,1]);lens=[7]*10
    (b,c,d),perm,r=schedule(m,y,lens)
    assert np.array_equal(perm,schedule(m,y,lens)[1]);assert np.all(perm!=np.arange(len(m)))
    np.testing.assert_allclose(b,sigmoid(np.clip(m,-5,5)/T),rtol=0,atol=1e-15)
    for ix in (slice(0,4),slice(4,8),slice(8,10)):
        assert abs(b[ix].mean()-c[ix].mean())<1e-12
        assert np.array_equal(np.sort(c[ix]),np.sort(d[ix]))
        assert np.all(np.diff(c[ix][np.argsort(m[ix])])>=0)
    assert np.all((d>.5)==(m>0)) and np.all(c[-2:]==.5)
    assert r['strata']==3


def test_singletons_and_strata_do_not_cross():
    (b,c,d),perm,meta=schedule([6.,8.,9.,10.],[0,0,1,1],[16,17,32,33])
    np.testing.assert_array_equal(perm,np.arange(4));assert meta['singleton_rows']==4
    np.testing.assert_allclose(b,c);np.testing.assert_array_equal(c,d)


@pytest.mark.parametrize('m,g,n',[([1],[1.],[8]),([1],[0],[65]),([1],[2],[5]),([np.inf],[0],[8]),([1,2],[0],[8])])
def test_bad_roster(m,g,n):
    with pytest.raises(ValueError):schedule(m,g,n)


def test_distillation_analytic_derivative_with_fixed_target():
    from math import log,exp
    def kl(student,q):
        p=1/(1+exp(-student/T))
        return .42*T*T*(q*log(q/p)+(1-q)*log((1-q)/(1-p)))
    def d(s,q):return (kl(s+1e-5,q)-kl(s-1e-5,q))/2e-5
    assert abs(d(.7,.95)-d(.7,.66))==pytest.approx(.42*T*abs(.95-.66),abs=1e-9)
