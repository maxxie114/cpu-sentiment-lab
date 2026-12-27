from pathlib import Path

import numpy as np
import pytest

import frozen_cache as f


def test_single_writer_and_no_replace(tmp_path):
    with f.writer(tmp_path):
        with pytest.raises(BlockingIOError):
            with f.writer(tmp_path):pytest.fail('second writer')
    f.bind(tmp_path/'evidence',{'ok':1})
    with pytest.raises(ValueError,match='binding'):f.bind(tmp_path/'evidence',{'ok':2})
    with pytest.raises(FileExistsError):f.save_new(tmp_path/'evidence',b'no')
    assert f.read(tmp_path/'evidence')=={'ok':1}


def test_fail_closed_under_alias(tmp_path):
    (tmp_path/'alias').symlink_to(tmp_path)
    with pytest.raises(ValueError,match='symlink'):
        with f.writer(tmp_path):pytest.fail('unsafe')


def test_resume_without_replay_and_corruption(tmp_path):
    rows=[[101,102],[101,204,102]]
    def mock(xs):return np.ones((5,2,96),np.float16),np.zeros((2,2),np.float32)
    v,h=f.chunk(tmp_path,0,rows,'A',mock)
    v2,h2=f.chunk(tmp_path,0,rows,'A',lambda x:pytest.fail('repeat'))
    assert np.array_equal(v2[0],[0,2,5]) and h==h2
    for r,lock in [(rows[::-1],'A'),(rows,'B')]:
        with pytest.raises(ValueError,match='identity'):f.chunk(tmp_path,0,r,lock,mock)
    (tmp_path/'part-000'/'logits.npy').write_bytes(b'bad')
    with pytest.raises(ValueError,match='tensor'):f.chunk(tmp_path,0,rows,'A',mock)


@pytest.mark.parametrize('v',[np.ones(2,np.float16),np.ones(1,np.float32),np.array([0,np.nan],np.float32)])
def test_malformed_array_has_no_completion_marker(tmp_path,v):
    with pytest.raises(ValueError,match='layout'):
        f.shard_record(tmp_path/'a',{},dict(k=((2,),'<f4')),lambda:dict(k=v))
    assert not (tmp_path/'a').exists()


def test_missing_or_extra_payload(tmp_path):
    shapes=dict(k=((2,),'<f4'));folder=tmp_path/'a'
    with pytest.raises(ValueError,match='missing'):f.shard_record(folder,{},shapes)
    f.shard_record(folder,{},shapes,lambda:dict(k=np.ones(2,np.float32)))
    (folder/'unexpected').touch()
    with pytest.raises(ValueError,match='inventory'):f.shard_record(folder,{},shapes)


def test_edit_labels_do_not_exist_and_reordering_fails(monkeypatch):
    for k,v in dict(N=3,GOLD=2,ROOTS=1,EDIT=1).items():monkeypatch.setattr(f,k,v)
    seq=[[101,900+i,102] for i in range(3)]
    a={'tokens':np.array([s+[0]*61 for s in seq],dtype='<i4'),'lengths':np.array([3]*3,dtype='u1'),
       'root_ix':np.array([0],dtype='<i4'),'source_ix':np.array([1],dtype='<i4'),'gold':np.array([0,1],dtype='u1')}
    b=dict(token_ids=f.digest(seq),root_order=f.digest([0]),source_order=f.digest([1]))
    assert f.validate_roster(a,b)==seq
    with pytest.raises(ValueError):f.validate_roster(dict(a,gold=np.array([1,0,1],dtype='u1')),b)
    with pytest.raises(ValueError):f.validate_roster(dict(a,tokens=a['tokens'][::-1]),b)
    with pytest.raises(ValueError):f.validate_roster(dict(a,source_ix=a['root_ix']),b)


def test_signed_diagnostics(monkeypatch):
    for k,v in dict(N=4,GOLD=2,EDIT=2).items():monkeypatch.setattr(f,k,v)
    out=f.diagnostics(np.array([[1,0],[0,2],[0,3],[2,0]],np.float32),np.arange(2),np.array([1,1]))
    assert out['changed']==2 and out['neg_to_pos']==out['pos_to_neg']==1
    assert out['mean_signed_margin_change']==0 and out['mean_absolute_margin_change']==4
    assert out['clean_teacher_vs_source_gold_disagreements']==1 and out['edited_gold_labels']==0
