"""Post-run additions; not part of the original public precommit."""
from cpu_sentiment.data import Row
from cpu_sentiment.scratch_data import key
from cpu_sentiment import phrase_symmetric_data as m


def cohorts():
    pairs=[]
    for i,label in enumerate((0,1,0,1),1):
        grade=0 if label==0 else 4
        a=Row(f'phrase:a{i}:train:{i}:left:{grade}',f'old {i}',label)
        b=Row(f'coverage:b{i}:train:{i+100}:{grade}:n',f'new {i}',label)
        pairs.append((a,b))
    old,broad=map(list,zip(*pairs))
    grades={key(x.text):{0 if x.label==0 else 4} for p in pairs for x in p}
    return old,broad,grades


def test_both_cross_tree_key_directions_are_screened(monkeypatch):
    monkeypatch.setattr(m,'MIN_PER_CLASS',1)
    old,broad,grades=cohorts()
    selected,a=m.screen_indices(old,broad,grades,{key(old[2].text)},{key(broad[3].text)})
    assert selected==[0,1] and a['counts']['excluded_cross_tree_key']==2


def test_broad_neutral_and_opposing_polarity_groups_are_screened(monkeypatch):
    monkeypatch.setattr(m,'MIN_PER_CLASS',1)
    old,broad,grades=cohorts()
    grades[key(broad[2].text)].add(2)
    grades[key(broad[3].text)].add(0)
    selected,a=m.screen_indices(old,broad,grades,set(),set())
    assert selected==[0,1] and a['counts']['excluded_neutral_conflict_or_missing']==2
