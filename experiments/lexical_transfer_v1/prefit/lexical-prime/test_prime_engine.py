"""Gradient and replay controls on synthetic CPU arrays only."""
import copy
import torch,pytest
from torch.nn import functional as F
import engine as e
import prime_engine as pe
from test_engine import toy,advance,check_same


def fixture():
    cfg,data,l,plan=toy();cfg['arch']['layers']=3
    return cfg,data,l,plan


def tensors():
    g=torch.Generator().manual_seed(909);return torch.randn(160,32,generator=g)*.16,torch.randn(160,32,generator=g).half()

def test_exact_summed_loss_against_autograd():
    w,t=tensors();ref=w.clone();p=pe.prime(w,t)
    for _ in range(12):
        ref.requires_grad_(True);loss=(1-F.cosine_similarity(ref[104:],t[104:].float(),dim=1)).sum()
        g=torch.autograd.grad(loss,ref)[0];ref=(ref-.06*g).detach()
    torch.testing.assert_close(w,ref,rtol=2e-5,atol=3e-7);assert len(p['mean_cosine'])==13

def test_specials_rng_targets_and_absence_of_copy():
    w,t=tensors();old=w.clone();target=t.clone();rng=torch.get_rng_state();a=pe.prime(w,t)
    assert torch.equal(rng,torch.get_rng_state()) and torch.equal(t,target)
    assert torch.equal(w[:104],old[:104]) and (w[104:]!=old[104:]).any(dim=1).all()
    assert 0.1<a['mean_cosine'][-1]<.99 and (F.cosine_similarity(t[104:].float(),w[104:])<.99999).all()
    assert a['before']==e.tensor_hash(old) and a['after']==e.tensor_hash(w)

@pytest.mark.parametrize('bad',['alias','nonfinite','zero','length','grad'])
def test_bad_input_rejected_before_modification(bad):
    w,t=tensors()
    if bad=='alias':t=w
    if bad=='nonfinite':t[-1,0]=torch.nan
    if bad=='zero':t[104]=0
    if bad=='length':t=t[:-1]
    if bad=='grad':t.requires_grad_()
    before=w.clone()
    with pytest.raises(ValueError):pe.prime(w,t)
    assert torch.equal(w,before)

@pytest.mark.parametrize('seed',[503,509,521])
def test_only_extra_stage_varies(seed):
    cfg,data,l,p=fixture();c=e.Engine(cfg,l,seed,'replay');advance(c,data,p,l.total);frozen=c.snapshot('toy')
    m=pe.PrimeEngine(cfg,l,seed,c.start);advance(m,data,p,l.total)
    assert c.trace==m.trace and [r[2] for r in m.stats]==[r[2] for r in c.stats]
    assert torch.equal(frozen['rng'],torch.get_rng_state()) and e.module_hash(c.student.state_dict())!=e.module_hash(m.student.state_dict())
    assert len(m.stats)==l.total and m.priming['steps']==12
    assert m.opt.state_dict()['state'][0]['step']==l.roots


def test_replay_unchanged_if_stage_is_skipped():
    cfg,d,l,p=fixture();c=e.Engine(cfg,l,503,'replay');advance(c,d,p,l.total);ref=c.snapshot('x')
    new=pe.PrimeEngine(cfg,l,503,c.start)
    for b in p:e.Engine.update(new,d,b)
    check_same(ref,e.Engine.snapshot(new,'x'))


def test_corrupt_receipt_rejected():
    cfg,d,l,p=fixture();start=e.Engine(cfg,l,503,'replay').start;m=pe.PrimeEngine(cfg,l,503,start);advance(m,d,p,2)
    for fault in ('absent','duration','before','identical','nonfinite'):
        saved=copy.deepcopy(m.snapshot('x'));meta=saved['priming']
        if fault=='absent':saved.pop('priming')
        if fault=='duration':meta['steps']=1
        if fault=='before':meta['before']='a'*64
        if fault=='identical':meta['after']=meta['target']
        if fault=='nonfinite':meta['mean_cosine'][4]=float('nan')
        with pytest.raises(ValueError):pe.PrimeEngine(cfg,l,503,start).restore(saved,'x',2)


def test_resume_never_repeats_priming(monkeypatch):
    cfg,d,l,p=fixture();start=e.Engine(cfg,l,503,'replay').start;one=pe.PrimeEngine(cfg,l,503,start);advance(one,d,p,2)
    two=pe.PrimeEngine(cfg,l,503,start);two.restore(one.snapshot('k'),'k',2)
    monkeypatch.setattr(pe,'prime',lambda *a:pytest.fail('duplicate'));advance(two,d,p,l.total);assert two.priming==one.priming


def test_production_schedule_and_footprint():
    layout=pe.PrimeLayout();assert layout.boundaries==[690,1380,2070,2760,3450,4140,4830,5082]
    assert set(layout.boundaries)<set(e.Layout().boundaries) and len(e.Layout().boundaries)==25
