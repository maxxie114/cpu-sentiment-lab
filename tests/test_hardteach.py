from collections import Counter

import numpy as np
import json
from cpu_sentiment.data import Row
from cpu_sentiment.research_hardteach import select_pool


def test_confident_disagreement_is_matched_and_targets_wrong_sign():
    rows=[Row(str(i),'Not dull' if i%2 else 'Glorious',0) for i in range(280)]
    seq=[[4]*12 for _ in rows]
    teacher=np.repeat([-8.,-4.,3.,4.,8.],56)
    learner=np.random.default_rng(93).normal(size=len(rows))
    cfg=dict(minimum_teacher_margin=4.,length_bins=[16,32],margin_bins=[6.,8.],take_fraction_per_stratum=.5,selection_seed=33)
    sel,audit=select_pool(rows,seq,teacher,learner,set(range(0,280,3)),cfg)
    json.dumps(audit)
    match=lambda ix:Counter((int(teacher[j]>0),abs(teacher[j]),j%2,j%3==0) for j in ix)
    assert match(sel[0])==match(sel[1])
    assert all(abs(teacher[j])>=4 for j in sel[1])
    assert all(x['hard_aligned']<=x['random_aligned'] for x in audit)
    assert sum((np.sign(teacher)*learner)[sel[1]])<sum((np.sign(teacher)*learner)[sel[0]])
