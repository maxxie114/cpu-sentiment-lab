"""Offline checks for masked contextual transfer, data binding and standalone model loading."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from cpu_sentiment import repr_data, repr_model, repr_train
from cpu_sentiment.data import Row, sha256
from cpu_sentiment.model import batchize, load_bundle, predict_one
from cpu_sentiment.util import get_json, put_json


def test_feature_mask_and_teacher_detachment():
    teacher=torch.tensor([[[1.,0.],[9.,2.]]],requires_grad=True)
    student=torch.tensor([[[0.,1.],[1.,3.]]],requires_grad=True)
    mask=torch.tensor([[True,False]])
    loss=repr_model.feature_loss(student,teacher,mask)
    assert loss.item()==pytest.approx(1.)
    changed=teacher.detach().clone(); changed[:,1]=torch.tensor([1.,3.])
    assert repr_model.feature_loss(student,changed,mask).item()==pytest.approx(1.)
    loss.backward()
    assert teacher.grad is None
    assert student.grad[0,0].abs().sum()>0 and student.grad[0,1].abs().sum()==0


def test_calibrated_logit_loss_clips_margin_and_detaches():
    cfg={'temperature':2.5,'teacher_margin_cap':5.}
    student=torch.tensor([[.1,.8],[.8,.2]],requires_grad=True)
    teacher=torch.tensor([[-70.,70.],[70.,-70.]],requires_grad=True)
    cap=torch.tensor([[-2.5,2.5],[2.5,-2.5]])
    loss=repr_model.distill_loss(student,teacher,cfg)
    torch.testing.assert_close(loss,repr_model.distill_loss(student,cap,cfg))
    loss.backward()
    assert teacher.grad is None and student.grad.abs().sum()>0


def test_feature_shard_values_order_and_masked_length(tmp_path):
    rows=[Row('train:1','short',1),Row('glue-train:2','a longer one',0),Row('train:3','last',0)]
    seq=[[1],[2,3,4],[5,6]]
    cfg=dict(feature_width=4,projection_seed=2,shard_rows=2)
    b=repr_data.bind(rows,seq,{'max_length':64},cfg)
    def teacher(items):
        values=np.array([i for one in items for i in one],dtype=np.float16)
        return np.broadcast_to(values[:,None,None],(len(values),2,4)).copy(),np.array([[s[0],0] for s in items],dtype=np.float32)
    repr_data.shards(tmp_path,b,seq,cfg,teacher)
    targets=repr_data.Targets(repr_data.shards(tmp_path,b,seq,cfg),2,4)
    pred,features=targets.pick([2,0,1],3,True)
    assert pred[:,0].tolist()==[5.,1.,2.]
    assert features[:,:,0,0].tolist()==[[5.,6.,0.],[1.,0.,0.],[2.,3.,4.]]
    with pytest.raises(ValueError,match='Unaligned feature length'):
        targets.pick([1],2,True)
    for altered in [repr_data.bind(rows[::-1],seq,{'max_length':64},cfg),repr_data.bind(rows,seq,{'max_length':48},cfg)]:
        with pytest.raises(ValueError,match='identity mismatch'):
            repr_data.shards(tmp_path,altered,seq,cfg)
    with pytest.raises(ValueError,match='sequence binding'):
        repr_data.shards(tmp_path,b,seq[::-1],cfg)
    path=tmp_path/'manifest.json'; old=get_json(path); changed=deepcopy(old)
    changed['shards'][0]['start']=1; put_json(path,changed)
    with pytest.raises(ValueError,match='alignment mismatch'):
        repr_data.shards(tmp_path,b,seq,cfg)
    put_json(path,old)
    shard=tmp_path/'0001-feat.npy'; shard.write_bytes(shard.read_bytes()+b'x')
    with pytest.raises(ValueError,match='hash mismatch'):
        repr_data.shards(tmp_path,b,seq,cfg)


def test_internal_and_dev_exclusion(monkeypatch,tmp_path):
    roots=[Row('train:1','root a',0),Row('train:2','root b',0),Row('train:3','root c',1),Row('train:4','root d',1)]
    dev=[Row('dev:1','untouched dev',1)]
    seen=[]
    def load(path,split):
        seen.append(split)
        return {'train':roots,'dev':dev}[split]
    monkeypatch.setattr(repr_data,'load_split',load)
    monkeypatch.setattr(repr_data,'read_phrases',lambda p:[Row('glue-train:1','untouched dev',1),
                                                         Row('glue-train:2','root d',1)])
    ex,ro,va,de,cache,_=repr_data.inputs(tmp_path,dict(internal_per_label=1,internal_salt='x'))
    assert seen==['train','dev'] and de==dev
    assert all(x.text not in {r.text for r in va+de} for x in ex+ro+cache)
    assert len(va)==2 and {r.label for r in va}=={0,1}
    with pytest.raises(ValueError,match='only training'):
        repr_data.bind(va+[dev[0]],[[1],[1],[1]],{},dict(projection_seed=1,feature_width=1))


def test_random_init_repeated_and_wordpiece_bundle_standalone(tmp_path,monkeypatch):
    vocab=tmp_path/'vocab.txt'
    vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nfilm\nfun\n')
    monkeypatch.setitem(repr_model.ASSETS,'vocab.txt',sha256(vocab))
    arch=dict(vocab_size=7,width=16,layers=2,heads=4,max_len=8,dropout=.1)
    cfg=dict(arch=arch,feature_width=4)
    m,_=repr_train.init(cfg,17); other,_=repr_train.init(cfg,17)
    for a,b in zip(m.parameters(),other.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    bundle=tmp_path/'standalone'
    meta=dict(kind=repr_model.KIND,max_len=8,arch=arch)
    repr_train.save(bundle,m,tmp_path,meta)
    vocab.unlink()
    model,tok,saved=load_bundle(bundle)
    assert saved==meta and predict_one(model,tok,meta,'fun film')['label'] in ('negative','positive')
    ids,mask=batchize([[2,5,3],[2,6,5,3]])
    changed=ids.clone(); changed[~mask]=6
    with torch.inference_mode():
        torch.testing.assert_close(model(ids,mask),model(changed,mask))
    (bundle/'vocab.txt').write_text('bad')
    with pytest.raises(ValueError,match='vocabulary hash'):
        load_bundle(bundle)


def test_projection_orthonormal_and_seeded():
    a=repr_data.project_matrix(24,8,29)
    torch.testing.assert_close(a.T@a,torch.eye(8),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(a,repr_data.project_matrix(24,8,29),atol=0,rtol=0)


def test_feature_and_transfer_optimizer_update_student_only():
    arch=dict(vocab_size=128,width=16,layers=2,heads=4,max_len=8,dropout=0.)
    cfg=dict(arch=arch,feature_width=4,weight_decay=.01,smoothing=.03,logit_weight=.42,
             teacher_margin_cap=5.,temperature=2.5)
    examples=[([2,7,3],0),([2,9,8,3],1)]
    class Fake:
        def pick(self, ix, length, include_features):
            assert ix==[0,1] and length==4 and include_features
            return torch.tensor([[3.,-3.],[-3.,3.]],requires_grad=True),torch.ones(2,4,2,4,requires_grad=True)
    model,head=repr_train.init(cfg,17)
    before=model.tokens.weight.detach().clone()
    types=torch.ones(128,16)
    opt=repr_train.optimizer(model,head,'feature',.003,cfg)
    terms,_=repr_train.step(model,head,opt,examples,[0,1],[0,1],Fake(),types,'feature',.75,cfg)
    assert all(x>0 for x in terms) and not torch.equal(before,model.tokens.weight)
    parts,hits=repr_train.step(model,head,opt,examples,[0,1],[0,1],Fake(),types,'transfer',.75,cfg)
    assert parts[0]==0 and hits==0 and all(x>0 for x in parts[1:])


def test_imdb_unlabeled_only_one_snippet_per_review_and_overlap_filter(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pyarrow.parquet as pq
    from cpu_sentiment import repr_aux
    from cpu_sentiment.scratch_data import key
    file=tmp_path/repr_aux.NAME
    file.write_text('synthetic fixture')
    monkeypatch.setattr(repr_aux,'SHA256',sha256(file))
    excluded='This very specific sentence belongs only to validation.'
    allowed='A long enough comment sees a bright ending.'
    another='The viewer felt joy by the ending tonight.'
    vals=[{'text':f'{excluded} {allowed} {another}','label':-1},
          {'text':allowed,'label':-1}]
    mock=SimpleNamespace(metadata=SimpleNamespace(num_rows=50000),
                         iter_batches=lambda **_:[SimpleNamespace(to_pylist=lambda:vals)])
    monkeypatch.setattr(pq,'ParquetFile',lambda _:mock)
    cfg=dict(sampling_salt='fixture',min_word_count=7,max_word_count=44,max_snippets=10)
    out=repr_aux.choose_snippets(tmp_path,{key(excluded)},cfg)
    assert len({r.id.split(':')[2] for r in out})==len(out)
    assert all(r.text!=excluded and r.id.startswith('train:imdb-unlabeled:') for r in out)
    assert len({key(r.text) for r in out})==len(out)
    vals[0]['label']=1
    with pytest.raises(ValueError,match='labeled review'):
        repr_aux.choose_snippets(tmp_path,{key(excluded)},cfg)


def test_deployment_selection_uses_dev_then_macro_f1_then_stable_name():
    from cpu_sentiment.repr_deploy import choose
    p=[dict(name=n,status='complete') for n in ['feature-s17','ce-s29','feature-s29']]
    q=[dict(name='imdb-transfer-s17',status='complete'),dict(name='sst-replay-s17',status='failed')]
    d={'feature-s17':dict(accuracy=.9,macro_f1=.9),'feature-s29':dict(accuracy=.91,macro_f1=.905),
       'ce-s29':dict(accuracy=.91,macro_f1=.905),'imdb-transfer-s17':dict(accuracy=.99,macro_f1=.99)}
    assert choose(p,q,d)['name']=='ce-s29'
    d['feature-s29']['macro_f1']=.906
    assert choose(p,q,d)['name']=='feature-s29'
    q[1]['status']='complete'; d['sst-replay-s17']=dict(accuracy=.86,macro_f1=.86)
    assert choose(p,q,d)['name']=='imdb-transfer-s17'
