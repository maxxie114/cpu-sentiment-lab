import pytest
from cpu_sentiment.data import Row
from cpu_sentiment.scratch_data import key
from cpu_sentiment import phrase_symmetric_data as m


def pair(i,label,root=None):
    root=root or f'train:{i}'
    return (Row(f'phrase:x{i}:{root}:left:{0 if label==0 else 4}',f'old {i}',label),
            Row(f'coverage:y{i}:train:{i+100}:{0 if label==0 else 4}:n',f'new {i}',label))


def test_symmetric_filters_and_balance(monkeypatch):
    monkeypatch.setattr(m,'MIN_PER_CLASS',1)
    pairs=[pair(1,0),pair(2,1),pair(3,0),pair(4,1)]
    old,broad=map(list,zip(*pairs));grades={key(x.text):{0 if x.label==0 else 4} for p in pairs for x in p}
    grades[key(old[2].text)].add(2)  # old neutral occurrence
    chosen,a=m.screen_indices(old,broad,grades,{key(old[3].text)},set())
    assert chosen==[0,1] and a['feasible'] and a['selected_per_class']==1
    assert a['counts']['excluded_neutral_conflict_or_missing']==1
    assert a['counts']['excluded_cross_tree_key']==1


def test_insufficient_classes_gives_no_partial_selection(monkeypatch):
    monkeypatch.setattr(m,'MIN_PER_CLASS',2)
    pairs=[pair(1,0),pair(2,1)];old,broad=map(list,zip(*pairs));g={key(x.text):{0 if x.label==0 else 4} for p in pairs for x in p}
    chosen,a=m.screen_indices(old,broad,g,set(),set())
    assert not chosen and not a['feasible']


def test_duplicate_old_root_reduced_before_balancing(monkeypatch):
    monkeypatch.setattr(m,'MIN_PER_CLASS',1)
    pairs=[pair(1,0,'train:1'),pair(2,0,'train:1'),pair(3,1,'train:3')];old,broad=map(list,zip(*pairs))
    g={key(x.text):{0 if x.label==0 else 4} for p in pairs for x in p}
    chosen,a=m.screen_indices(old,broad,g,set(),set())
    assert len(chosen)==2 and a['counts']['old_root_repeats_removed']==1


def test_reused_witness_root_rejected():
    old,broad=pair(1,0);broad=Row('coverage:y1:train:1:0:n','new 1',0)
    with pytest.raises(ValueError,match='Witness root overlap'):m.screen_indices([old],[broad],{},set(),set())
