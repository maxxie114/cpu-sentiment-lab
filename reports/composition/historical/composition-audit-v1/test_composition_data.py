from cpu_sentiment.composition_data import sample_and_pair


def row(root,grade=(4,3,2)):
    return dict(root=root,parent='parent '+root,left='left '+root,right='right '+root,grades=list(grade))


def test_pairing_is_deterministic_and_exact_grade_matched():
    rows=[row('a'),row('b'),row('c'),row('d',(0,1,2)),row('e',(0,1,2))]
    a,stats=sample_and_pair(rows);b,stats2=sample_and_pair(list(reversed(rows)))
    assert a==b and stats==stats2 and stats['triples_selected']==4
    for u,v in a:
        assert u['root']!=v['root'] and u['grades']==v['grades']
        assert {u[x] for x in ('parent','left','right')}.isdisjoint({v[x] for x in ('parent','left','right')})


def test_one_triple_per_root_and_disjoint_endpoints():
    same=row('a');same2=dict(same,parent='second a')
    b=row('b');b['left']=same['left']
    blocks,stats=sample_and_pair([same,same2,b])
    used=[x['root'] for pair in blocks for x in pair]
    assert len(used)==len(set(used)) and stats['chosen_roots']==2
