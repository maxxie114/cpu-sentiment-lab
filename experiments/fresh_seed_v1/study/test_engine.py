"""Tiny synthetic CPU fixtures only. No actual teacher data, study model or held split."""
import copy
import random

import numpy as np
import pytest
import torch

import engine as e
from frozen_cache import digest
from paired_core import ARMS


class Noise:
    def __init__(self,seq):
        self.seq=seq;self.last=[]

    def pick(self,indices,length,features):
        self.last=indices.copy()
        y=torch.zeros(len(indices),2);z=torch.zeros(len(indices),length,2,6)
        for j,i in enumerate(indices):
            y[j,1]=(i-15)/10
            z[j,:len(self.seq[i])]=torch.arange(12).reshape(2,6)+i/10
        return y,z


def toy():
    cfg={'arch':dict(vocab_size=256,width=16,layers=2,heads=2,max_len=10,dropout=.14),
         'feature_width':6,'learning_rate':.0012,'root_learning_rate':.00032,'weight_decay':.045,
         'logit_weight':.42,'temperature':2.5,'teacher_margin_cap':5.,'smoothing':.035}
    seq=[[101,105+i]+[110+i]*(1+i%4)+[102] for i in range(16)]
    seq.extend([[101,160+i]+seq[i][2:] for i in range(12)])
    a=e.Corpus(seq,np.array([0,1]*8,dtype=np.uint8),list(range(12)),list(range(8)),Noise(seq),
               torch.arange(256*16,dtype=torch.float32).reshape(256,16)/1000)
    a.validate(cfg)
    l=e.Layout(expanded=4,roots=4,stride=2,root_stride=2,per_pass=4,root_pass=4)
    plan=[(list(range(4*i,4*i+4)),list(range(12))) for i in range(4)]+[([i,i+4],[]) for i in range(4)]
    return cfg,a,l,plan


def check_same(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:check_same(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):check_same(x,y)
    else:assert a==b


def advance(engine,data,plan,end):
    for j in range(engine.step,end):engine.update(data,plan[j])


def commit(tmp,engine,prev=None,lock='test'):
    return e.write_checkpoint(tmp,engine,lock,prev,lambda:1.,lambda:1.)


@pytest.mark.parametrize('arm',ARMS)
def test_multi_interrupt_bitwise_including_root_boundary(tmp_path,arm):
    cfg,data,l,plan=toy()
    direct=e.Engine(cfg,l,503,arm);advance(direct,data,plan,8)
    model=e.Engine(cfg,l,503,arm);prev=None
    for step in (2,4,6,8):
        advance(model,data,plan,step);prev=commit(tmp_path,model,prev)
        torch.randn(350);random.seed(11);np.random.seed(13)
        model=e.Engine(cfg,l,503,arm);assert e.resume(tmp_path,model,'test')==prev
    check_same(direct.snapshot('test'),model.snapshot('test'))
    assert len(model.stats)==8 and model.opt.state_dict()['state'][0]['step']==4


def test_paired_identity_but_different_parameters():
    cfg,d,l,plan=toy();results=[]
    for arm in ARMS:
        m=e.Engine(cfg,l,509,arm);advance(m,d,plan,8);results.append(m)
    assert len({m.start for m in results})==1
    assert len({digest(m.trace) for m in results})==1
    assert len({e.module_hash(m.student.state_dict()) for m in results})==3
    assert e.Engine(cfg,l,521,'edit').start!=results[0].start


def test_auxiliary_index_semantics_and_shapes():
    cfg,d,l,plan=toy();ix,v=plan[0]
    x,m,g,t,z=d.expand(ix,v,'replay');assert d.targets.last==ix+v
    y,m2,g2,t2,z2=d.expand(ix,v,'edit');assert d.targets.last==ix+[16+i for i in v]
    assert torch.equal(m,m2) and torch.equal(g,g2) and len(g)==4
    assert torch.equal(x[:4],y[:4]) and not torch.equal(x[4:],y[4:])
    assert torch.equal(t[:4],t2[:4]) and not torch.equal(t[4:],t2[4:])
    for bad in [-1,16,False]:
        with pytest.raises(ValueError,match='batch'):d.expand([bad],v,'edit')
    with pytest.raises(ValueError,match='batch'):d.expand(ix,[0]*12,'edit')


def test_root_no_feature_access_or_head_training():
    cfg,d,l,plan=toy();m=e.Engine(cfg,l,503,'edit');advance(m,d,plan,4)
    old=e.module_hash(m.head.state_dict());d.targets=None;d.types=None
    advance(m,d,plan,8);assert old==e.module_hash(m.head.state_dict())
    with pytest.raises(ValueError,match='bounds'):m.update(d,plan[0])


def test_recovery_rejects_missing_record_and_edited_bytes(tmp_path):
    cfg,d,l,plan=toy();m=e.Engine(cfg,l,521,'anneal');advance(m,d,plan,2);prev=commit(tmp_path,m)
    with pytest.raises(ValueError,match='existing'):commit(tmp_path,m)
    advance(m,d,plan,4);commit(tmp_path,m,prev)
    with pytest.raises(ValueError,match='chain'):e.resume(tmp_path,m,'other')
    cp=tmp_path/'step-0002';cp.rename(tmp_path/'lost')
    with pytest.raises(ValueError,match='gap'):e.resume(tmp_path,m,'test')
    (tmp_path/'lost').rename(cp)
    with (cp/'state.pt').open('ab') as f:f.write(b'drift')
    with pytest.raises(ValueError,match='payload'):e.resume(tmp_path,m,'test')


@pytest.mark.parametrize('field',['moment','counter','param','weight','head','rate','step','trace','rng','init'])
def test_reject_bad_snapshot(field):
    cfg,d,l,plan=toy();m=e.Engine(cfg,l,503,'edit');advance(m,d,plan,2)
    x=copy.deepcopy(m.snapshot('test'));mom=x['optimizer']['state'][0]
    if field=='moment':mom.pop('exp_avg')
    if field=='counter':mom['step'].fill_(1)
    if field=='param':x['optimizer']['param_groups'][0]['params'].reverse()
    if field=='weight':x['student']['tokens.weight'][0,0]=float('nan')
    if field=='head':del x['head']['last.weight']
    if field=='rate':x['stats'][0][2]+=1e-6
    if field=='step':x['step']=True
    if field=='trace':x['trace'][1]='wrong'
    if field=='rng':x['rng']=x['rng'][:3]
    if field=='init':x['initial']='wrong'
    with pytest.raises(ValueError):m.restore(x,'test',2)


def test_planner_and_schedule_bounds():
    l=e.Layout();assert len(l.boundaries)==25 and l.boundaries[20:]==[4830,4893,4956,5019,5082]
    cfg,d,_,_=toy()
    assert e.lr_at(cfg,l,0)==.0012/338
    assert e.lr_at(cfg,l,4829)==pytest.approx(.19*.0012)
    assert e.lr_at(cfg,l,4830)==pytest.approx(.00032/18,rel=1e-15,abs=0)
    assert e.lr_at(cfg,l,5081)==pytest.approx(.19*.00032)
    with pytest.raises(ValueError):e.lr_at(cfg,l,-1)


def test_terminal_parameter_drift_rejected_before_commit(tmp_path):
    cfg,d,l,plan=toy();m=e.Engine(cfg,l,503,'replay');advance(m,d,plan,2)
    with torch.no_grad():m.student.tokens.weight[0,0]=float('nan')
    with pytest.raises(ValueError,match='nonfinite checkpoint'):commit(tmp_path,m)
    assert not list(tmp_path.iterdir())
