from cpu_sentiment import phrase_target_data as m


def tri(root,p,l,r,grades):return dict(root=root,parent=p,left=l,right=r,grades=grades)


def test_model_free_selection_is_balanced_and_stable(monkeypatch):
    monkeypatch.setattr(m,'MIN_PER_CLASS',1);monkeypatch.setattr(m,'MAX_PER_CLASS',2)
    a=tri('a','great film','great','film',[4,4,2]);b=tri('b','poor film','poor','film',[0,0,2])
    x,info=m.select([(a,b)]);y,again=m.select([(b,a)])
    assert x==y and info==again and info['feasible'] and info['selected_negative']==info['selected_positive']
    assert all(row.label in (0,1) for row in x) and 'film' not in [r.text for r in x]


def test_replay_root_overlap_excluded_and_source_identity_retained(monkeypatch):
    from cpu_sentiment.scratch_data import key
    monkeypatch.setattr(m,'MIN_PER_CLASS',1);monkeypatch.setattr(m,'MAX_PER_CLASS',10)
    a=tri('train:10','root positive','very good','neutral',[4,4,2]);b=tri('train:11','root negative','very bad','neutral',[0,0,2])
    rows,info=m.select([(a,b)],{key('root positive'),key('root negative')})
    assert info['feasible'] and info['counters']['root_replay_overlap_groups_excluded']==2
    assert all(':train:' in r.id and (':left:' in r.id or ':right:' in r.id or ':parent:' in r.id) for r in rows)


def test_conflicting_polarity_and_neutral_groups_excluded(monkeypatch):
    monkeypatch.setattr(m,'MIN_PER_CLASS',1);monkeypatch.setattr(m,'MAX_PER_CLASS',10)
    a=tri('a','shared','very good','neutral',[4,4,2]);b=tri('b','shared','very bad','neutral',[0,0,2])
    rows,info=m.select([(a,b)]);assert info['feasible']
    assert 'shared' not in [r.text for r in rows] and 'neutral' not in [r.text for r in rows]
