from cpu_sentiment.data import Row
from cpu_sentiment import phrase_coverage_data as m


def test_match_slots_recovers_non_greedy_root_allocation():
    old=[Row('x','x',0),Row('y','y',1)]
    seq=[[1,2],[1,2,3]]
    # The negative phrase can use either root; positive can use only root a.
    groups={'neg':(0,'negative',[('a',0,'n'),('b',0,'n')],2),
            'pos':(1,'positive',[('a',4,'n')],3)}
    rows,a=m.match_slots(old,seq,groups)
    assert a['feasible'] and len(rows)==2
    assert [r.label for r in rows]==[0,1]
    assert ':b:' in rows[0].id and ':a:' in rows[1].id


def test_match_slots_reports_deficit_not_partial_selection():
    rows,a=m.match_slots([Row('x','x',0),Row('y','y',0)],[[1,2],[1,2]],
                         {'only':(0,'neg',[('a',0,'n')],2)})
    assert not rows and not a['feasible'] and a['needed']==2 and a['matched']==1
    assert a['deficits']=={'0:2':1}


def test_archived_root_provenance():
    assert m.old_root(Row('phrase:abc:train:123:left:0','x',0))=='train:123'
