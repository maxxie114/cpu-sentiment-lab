import copy
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cpu_sentiment.instance_replication import (
    CONFIG,checkpoint_identity,ensure_fit_allowed,instance_loss,objective,output_guard,writer,dev,
    install_bundle,validate_frozen_arms,prediction_file,verify_anchor,
)


def test_instance_loss_symmetry_permutation_and_gradient():
    a=torch.tensor([[1.,2.,-1.],[-.5,1.,2.],[.3,-1.,1.]],requires_grad=True)
    b=torch.tensor([[.8,2.,-.5],[-.2,1.,1.],[.1,-.4,1.]],requires_grad=True)
    v=instance_loss(a,b);p=torch.tensor([2,0,1])
    assert torch.allclose(v,instance_loss(a[p],b[p]),atol=1e-6)
    assert torch.allclose(v,instance_loss(b,a),atol=1e-6)
    v.backward();assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    assert abs(instance_loss(torch.ones(1,3),torch.ones(1,3)).item())<1e-6
    with pytest.raises(ValueError):instance_loss(a,b,0.)


def test_sham_executes_same_finite_graph_and_weight_is_only_difference():
    a=torch.tensor([[1.,0.],[0.,1.]],requires_grad=True);b=torch.tensor([[.5,.3],[.3,.5]],requires_grad=True)
    labels=torch.tensor([0,1]);anchor=torch.tensor([[1.,0.],[0.,1.]])
    f=torch.tensor([[1.,2.],[2.,1.]],requires_grad=True);g=torch.tensor([[1.,1.],[2.,.5]],requires_grad=True)
    sham,c1=objective(a,b,labels,anchor,f,g,0.);treat,c2=objective(a,b,labels,anchor,f,g,.1)
    assert torch.isfinite(c1) and torch.allclose(c1,c2)
    assert torch.allclose(treat-sham,.1*c1,atol=1e-6)
    with pytest.raises(ValueError):objective(a,b,labels,anchor,f,g,.2)


def test_checkpoint_and_marker_guards(tmp_path):
    q=dict(arm='sham',seed=419,lock_sha256='L',plan_sha256='P',total_updates=2,next_batch=1,rng_trace=['h'])
    checkpoint_identity(q,'sham',419,'L','P',2)
    for field,bad in [('arm','instance'),('seed',421),('lock_sha256','other'),('plan_sha256','other'),('next_batch',3),('rng_trace',[])]:
        x=dict(q);x[field]=bad
        with pytest.raises(ValueError):checkpoint_identity(x,'sham',419,'L','P',2)
    ensure_fit_allowed(tmp_path)
    for name in ['freeze.json','dev-opened.json']:
        p=tmp_path/name;p.write_text('{}')
        with pytest.raises(ValueError):ensure_fit_allowed(tmp_path)
        p.unlink()
    with pytest.raises(ValueError):dev(SimpleNamespace(out=tmp_path))


def test_anchor_rejects_self_consistent_untrusted_sidecar(tmp_path):
    import hashlib
    from cpu_sentiment.instance_replication import ROOTS_HASH,BASE
    p=tmp_path/'anchor.safetensors';p.write_bytes(b'arbitrary wrong logits')
    sidecar=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows_sha256=ROOTS_HASH,
                 shape=[6047,2],source=BASE['model.safetensors'])
    with pytest.raises(ValueError,match='independently verified'):verify_anchor(p,sidecar,ROOTS_HASH)


def test_output_guard_rejects_prior_paths():
    from pathlib import Path
    q=SimpleNamespace(out=Path('/agent/workspace/recovery/supcon-run/arms/bad'),base=Path('/agent/workspace/recovery/candidate'),
                      data=Path('/agent/workspace/recovery/data'),control=Path('/agent/workspace/recovery/rdrop-run'))
    with pytest.raises(ValueError):output_guard(q)


def test_single_writer_lock_rejects_second_process(tmp_path):
    code='''from pathlib import Path\nimport sys\nfrom cpu_sentiment.instance_replication import writer\ntry:\n with writer(Path(sys.argv[1])): pass\nexcept RuntimeError: sys.exit(7)\nsys.exit(0)'''
    with writer(tmp_path):
        r=subprocess.run([sys.executable,'-c',code,str(tmp_path)],env=os.environ.copy())
        assert r.returncode==7


def test_freeze_rejects_changed_bundle_even_with_modified_done(tmp_path):
    from cpu_sentiment.scratch_plus import hashes
    from cpu_sentiment.util import put_json
    f=dict(lock_sha256='L',arms=[]);locks={'batch_plan_sha256':{'419':'P419','421':'P421'}}
    for seed in (419,421):
        for arm in ('sham','instance'):
            d=tmp_path/'arms'/f'{arm}-{seed}';b=d/'bundle';b.mkdir(parents=True)
            (b/'weights').write_text('original')
            rec=dict(arm=arm,seed=seed,lock_sha256='L',plan_sha256=locks['batch_plan_sha256'][str(seed)],
                     updates=63,rng_trace=['x']*63,bundle_sha256=hashes(b),internal={'accuracy':.5})
            put_json(d/'done.json',rec);f['arms'].append(rec)
    validate_frozen_arms(tmp_path,f,locks)
    d=tmp_path/'arms'/'instance-419';(d/'bundle'/'weights').write_text('changed')
    altered=json.loads((d/'done.json').read_text());altered['bundle_sha256']=hashes(d/'bundle');put_json(d/'done.json',altered)
    with pytest.raises(ValueError,match='frozen'):validate_frozen_arms(tmp_path,f,locks)


def test_terminal_bundle_atomic_recovery(tmp_path,monkeypatch):
    from cpu_sentiment import instance_replication as m
    from safetensors.torch import save_file
    from cpu_sentiment.util import put_json
    import hashlib
    base=tmp_path/'base';base.mkdir();(base/'vocab.txt').write_text('vocab')
    monkeypatch.setitem(m.BASE,'vocab.txt',hashlib.sha256(b'vocab').hexdigest())
    def fake_save(path,model,base,meta):
        path.mkdir();put_json(path/'model.json',meta);(path/'vocab.txt').write_text('vocab')
        save_file({k:v.detach().contiguous() for k,v in model.state_dict().items()},str(path/'model.safetensors'))
    monkeypatch.setattr(m,'save',fake_save)
    model=nn.Linear(2,2);d=tmp_path/'arm';d.mkdir();(d/'bundle.pending').mkdir();(d/'bundle.pending'/'partial').write_text('keep')
    install_bundle(d,model,base,{'kind':'toy'},0,1)
    assert (d/'bundle/model.safetensors').is_file() and len(list(d.glob('bundle.interrupted-*')))==1
    install_bundle(d,model,base,{'kind':'toy'},1,1)
    with torch.no_grad():model.weight.add_(1)
    with pytest.raises(ValueError,match='Bundle/checkpoint'):install_bundle(d,model,base,{'kind':'toy'},1,1)


def test_prediction_cache_atomic_recovery_and_tamper(tmp_path,monkeypatch):
    from cpu_sentiment import instance_replication as m
    class Dummy(nn.Module):
        def forward(self,ids,mask):return torch.stack((ids[:,0].float(),-ids[:,0].float()),-1)
    d=tmp_path/'arms'/'sham-419'/'bundle';d.mkdir(parents=True);(d/'model.safetensors').write_text('stub')
    monkeypatch.setattr(m,'load_bundle',lambda p:(Dummy(),None,{}))
    a=SimpleNamespace(out=tmp_path);data=[([2,1],0),([1],1)];r={'arm':'sham','seed':419}
    first=prediction_file(a,r,data,'devhash');assert first['correct']==1
    final=tmp_path/'dev'/'sham-419';pending=tmp_path/'dev'/'sham-419.pending';final.rename(pending)
    monkeypatch.setattr(m,'load_bundle',lambda p:(_ for _ in ()).throw(RuntimeError('must not rerun prediction')))
    second=prediction_file(a,r,data,'devhash');assert second==first and final.exists()
    (final/'prediction.json').write_text('{}')
    with pytest.raises(ValueError,match='cache'):prediction_file(a,r,data,'devhash')


def test_dropout_trace_and_interrupted_resume_match():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__();self.hidden=nn.Linear(3,4);self.drop=nn.Dropout(.3);self.head=nn.Linear(4,2)
        def forward(self,x):
            v=self.drop(self.hidden(x));return self.head(v),v
    x=torch.tensor([[1.,2.,3.],[1.,0.,2.],[0.,2.,1.],[1.,-1.,.5]])
    labels=torch.tensor([0,1,0,1]);anchor=torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
    def init():
        torch.manual_seed(419);m=Toy();opt=torch.optim.AdamW(m.parameters(),lr=.001);return m,opt
    def steps(m,opt,weight,start,end,trace):
        for _ in range(start,end):
            trace.append(torch.random.get_rng_state().clone())
            a,va=m(x);b,vb=m(x);loss,_=objective(a,b,labels,anchor,va,vb,weight)
            opt.zero_grad();loss.backward();opt.step()
    m1,o1=init();t1=[];steps(m1,o1,.1,0,4,t1)
    m2,o2=init();t2=[];steps(m2,o2,.1,0,2,t2)
    snap=dict(model=copy.deepcopy(m2.state_dict()),opt=copy.deepcopy(o2.state_dict()),rng=torch.random.get_rng_state().clone())
    m3,o3=init();m3.load_state_dict(snap['model']);o3.load_state_dict(snap['opt']);torch.random.set_rng_state(snap['rng'])
    steps(m3,o3,.1,2,4,t2)
    assert all(torch.equal(a,b) for a,b in zip(t1,t2))
    assert all(torch.equal(a,b) for a,b in zip(m1.parameters(),m3.parameters()))
    c,oc=init();tc=[];steps(c,oc,0.,0,4,tc)
    assert all(torch.equal(a,b) for a,b in zip(t1,tc))
    assert any(not torch.equal(a,b) for a,b in zip(m1.parameters(),c.parameters()))
