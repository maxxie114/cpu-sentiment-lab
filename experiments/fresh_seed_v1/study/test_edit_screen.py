from dataclasses import fields

import pytest

from edit_screen import Edit, one_piece, replacements, neutral_positions
from cpu_sentiment.research_tree_audit import parse


def swap(s, neutral=True, donors=('film',)):
    x=s.split(); mask=[neutral]*len(x)
    return list(replacements(x,mask,set(donors)))


def test_neutral_mask_tracks_inorder_leaf_positions():
    assert neutral_positions(parse('(1 (3 (2 a) (4 gem)) (1 (2 movie) (1 ends)))')) == (True,False,True,False)


def test_single_swap_no_inherited_labels():
    assert swap('this movie is a long slow journey') == [(1,'this film is a long slow journey')]
    assert {f.name for f in fields(Edit)} == {'source_id','root_id','position','clean','edited'}


@pytest.mark.parametrize('cue',['not', 'hardly', 'never', "isn't", 'without', 'more', 'but', 'least', 'only'])
def test_protected_neighbors(cue):
    assert not swap('one is '+cue+' a movie about the sea')


def test_neutral_and_donor_witnesses_required():
    text='this movie is a long slow journey'
    assert not swap(text,False)
    assert not swap(text,donors=())
    with pytest.raises(ValueError,match='misaligned'):
        list(replacements(text.split(),[True],{'film'}))


def test_short_repeated_and_article_errors_excluded():
    assert not swap('this movie is short')
    assert not swap('a movie about making a film in the city')
    assert not swap('an actor in a silent ghost story',donors=('performer',))


def test_alignment_constraints():
    assert one_piece([101,201,102],[101,202,102])
    for b in [[101,201,102],[101,100,102],[101,201,207,102],[101,202,106]]:
        assert not one_piece([101,201,102],b)
    assert not one_piece([101]+[201]*63+[102],[101]+[201]*62+[202,102])
