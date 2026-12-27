import numpy as np
from cpu_sentiment.research_cad import chosen, make_plan, shifted
from cpu_sentiment.research_cad_extract import sentences


def test_candidate_is_confident_on_both_and_capped_one_per_group():
    rows=[('g1','good','poor',.6),('g1','nice','bad',.8),('g2','love','hate',.7)]
    ix,a=chosen(rows,np.array([3.,4.,4.,-4.,-3.,1.]),{'minimum_teacher_margin':2.5})
    assert ix==[1] and a['teacher_gated_pairs_before_group_cap']==2


def test_rotation_has_no_fixed_points_and_preserves_negatives():
    for n in (2,24,99):
        idx=shifted(n,798)
        assert sorted(idx.tolist())==list(range(n)) and not (idx==np.arange(n)).any()
    pp=list(make_plan(24,200,9,1,dict(batch_pairs=6,root_batch=6,minimum_steps_per_epoch=10)))
    assert len(pp)==10 and len(np.unique(np.concatenate([v[1] for v in pp])))==60
    assert all(len(np.unique(ix))==6 for ix,_ in pp)
    assert sentences('One film. Two films! <br/> A third film?')==['One film.','Two films!','A third film?']
