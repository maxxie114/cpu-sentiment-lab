"""Tests use tiny random inputs only. No real train, dev or test examples."""
from types import SimpleNamespace
import copy
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import confidence_root as c
from confidence_metrics import statistics, NAMES
from test_engine import toy,check_same,advance
from cpu_sentiment.repr_model import distill_loss


def test_guard_blocks_setup_without_parent(tmp_path):
    with pytest.raises(ValueError,match='not finished'):
        c.execute(SimpleNamespace(run=tmp_path,primary=tmp_path))
    assert not list(tmp_path.iterdir())


def test_overlapping_output_rejected(tmp_path):
    a=SimpleNamespace(run=tmp_path,primary=tmp_path/'eval',cache=tmp_path/'cache',config=tmp_path/'config',out=tmp_path/'bad')
    with pytest.raises(ValueError,match='overlapping'):c.validate_dirs(a)


def test_bounded_logits_reproduce_existing_formula_with_float_tolerance():
    cfg,_,_,_=toy();teacher=torch.tensor([[-5.,4.],[.1,-.4],[10.,0.],[1.,1.]])
    student=torch.tensor([[.1,.5],[.1,.4],[-.7,2.],[2.,-3.]],requires_grad=True)
    labels=torch.tensor([0,1,1,1]);q=torch.sigmoid((teacher[:,1]-teacher[:,0]).clip(-5,5)/2.5)
    expected=.58*F.cross_entropy(student,labels,label_smoothing=.035)+.42*distill_loss(student,teacher,cfg)
    actual=c.mixture(student,labels,q)
    torch.testing.assert_close(actual,expected,atol=5e-7,rtol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(actual,student)[0],torch.autograd.grad(expected,student)[0],atol=1e-7,rtol=1e-6)


def test_confidence_gradient_has_no_second_softening_or_clipping():
    x=torch.tensor([[1.,2.]],requires_grad=True);label=torch.tensor([1]);a,b=.98,.71
    def gradient(q):return torch.autograd.grad(c.mixture(x,label,torch.tensor([q])),x)[0][0,1]
    assert float(gradient(a)-gradient(b))==pytest.approx(-.42*2.5*(a-b),abs=1e-6)


@pytest.mark.parametrize('bad',[0.,1.,-1.,1.1,float('nan'),float('inf')])
def test_reject_bad_targets(bad):
    with pytest.raises(ValueError):c.mixture(torch.ones((1,2)),torch.tensor([0]),torch.tensor([bad]))


def test_no_target_grad_or_bad_class():
    with pytest.raises(ValueError):c.mixture(torch.ones((1,2)),torch.tensor([0]),torch.tensor([.4],requires_grad=True))
    with pytest.raises(ValueError):c.mixture(torch.ones((1,2)),torch.tensor([2]),torch.tensor([.4]))


def test_all_full_root_learning_rates_preserved():
    cfg,_,_,_=toy()
    assert c.LAYOUT.boundaries==[63,126,189,252]
    for i in range(252):
        assert c.engine.lr_at(cfg,c.LAYOUT,i)==c.engine.lr_at(cfg,c.study.LAYOUT,4830+i)


def fixture():
    cfg,data,old_layout,plan=toy()
    # Four root epochs of one batch each allow testing each phase seed.
    old_layout=c.engine.Layout(expanded=4,roots=4,stride=2,root_stride=1,per_pass=4,root_pass=1)
    old=c.engine.Engine(cfg,old_layout,503,'replay');advance(old,data,plan,4)
    initial=copy.deepcopy(old.student.state_dict());head=copy.deepcopy(old.head.state_dict())
    advance(old,data,plan,8)
    targets=torch.full((len(data.gold),),float('nan'));targets[:8]=torch.linspace(.1,.9,8)
    def make(arm='aligned'):
        return c.RootEngine(cfg,503,arm,initial,head,targets,c.RootLayout(roots=4,root_pass=1),4)
    return old,data,plan[4:],make


@pytest.mark.parametrize('variant',c.VARIANTS)
def test_branch_recovery_and_parent_trace(tmp_path,variant):
    old,d,p,make=fixture();parent_trace=old.trace[4:];ref={k:c.digest(parent_trace[:k]) for k in range(1,5)}
    direct=make(variant);advance(direct,d,p,4)
    assert parent_trace==direct.trace
    assert c.engine.module_hash(direct.student.state_dict())!=c.engine.module_hash(old.student.state_dict())
    assert c.study.fit_segments(tmp_path,'toy',make(variant),d,p,2,ref)==2
    resumed=make(variant);assert c.study.fit_segments(tmp_path,'toy',resumed,d,p,4,ref)==4
    check_same(direct.snapshot('toy'),resumed.snapshot('toy'))
    done,trace=c.study.check_done(tmp_path,'toy',direct.start,direct.layout)
    assert trace==ref and done['steps']==4 and done['rng']==c.engine.tensor_hash(torch.get_rng_state())


def test_off_roster_and_auxiliary_batches_rejected():
    _,d,p,make=fixture()
    with pytest.raises(ValueError,match='signal'):make().update(d,([9],[]))
    with pytest.raises(ValueError,match='non-root'):make().update(d,([2],[0]))
    with pytest.raises(ValueError,match='non-root'):make().update(d,([2,2],[]))


def test_arm_schedule_balanced():
    assert len(c.ORDER)==len(set(c.ORDER))==9
    for j in range(3):assert {v for _,v in c.ORDER[j::3]}==set(c.VARIANTS)


def synthetic_results():
    result={}
    for name in NAMES:
        pred={'replay':[0,0,0,0],'rotated':[0,0,1,0],'aligned':[1,1,1,0],'capped':[1,0,1,0]}[name.split('-')[1]]
        result[name]=dict(name=name,n=4,correct=sum(pred),cross_entropy=.5,predictions=pred)
    return result


def test_contrast_directions_and_group_weights():
    v=statistics(['a','a','b','c'],[1]*4,synthetic_results(),draws=503)
    assert v['groups']==3 and v['primary']=='aligned_minus_rotated'
    r=v['contrasts'];assert r[v['primary']]['mean']==.5
    assert r['aligned_minus_capped']['mean']==.25 and r['capped_minus_replay']['mean']==.5
    rng=np.random.default_rng(20261228);expected=[]
    for _ in range(503):
        k=rng.integers(3,size=3).tolist().count(0);expected.append(2*k/(3+k))
    assert r[v['primary']]['descriptive_percentile_95']==np.quantile(expected,[.025,.975]).tolist()


def test_reject_partial_inventory_and_malformed_result():
    v=synthetic_results();v.pop('509-aligned')
    with pytest.raises(ValueError):statistics(list('abcd'),[1]*4,v,draws=10)
    v=synthetic_results();v['509-aligned']['predictions'][0]=True
    with pytest.raises(ValueError):statistics(list('abcd'),[1]*4,v,draws=10)


def test_audit_reproduces_paired_statistics_and_detects_drift():
    from confidence_eval import recalculate
    rng=np.random.default_rng(4);n=50;gold=rng.integers(2,size=n).tolist();keys=[str(x) for x in range(n)];rows={}
    for name in sorted(NAMES):
        y=rng.integers(2,size=n).tolist();z=[[float(1-v),float(v)] for v in y]
        count=sum(u==v for u,v in zip(y,gold));ce=float(np.logaddexp(0,-1)+(n-count)/n)
        rows[name]=dict(name=name,n=n,predictions=y,logits=z,cross_entropy=ce,correct=count)
    report=statistics(keys,gold,rows,draws=701)
    assert recalculate(keys,gold,rows,report,701)['pairs_verified']==9
    report['contrasts']['aligned_minus_rotated']['descriptive_percentile_95'][0]+=.002
    with pytest.raises(ValueError,match='interval'):recalculate(keys,gold,rows,report,701)


def test_evaluator_rejects_missing_second_freeze_before_scoring(tmp_path,monkeypatch):
    import confidence_eval as evaluate
    a=SimpleNamespace(evidence=tmp_path/'out',out=tmp_path,branch_freeze_sha='bad')
    monkeypatch.setattr(evaluate.ev,'inputs',lambda *_:pytest.fail('premature scoring'))
    with pytest.raises(ValueError):evaluate.score(a)
    assert not a.evidence.exists()


def test_exact_root_target_placement_large_synthetic():
    n=6047;idx=np.arange(n)[::-1].copy();gold=np.arange(n+9)%2
    rng=np.random.default_rng(812);z=torch.tensor(rng.normal(0,6,(n,2)),dtype=torch.float32)
    class MockTargets:
        def pick(self,indices,length,extra):
            assert indices==idx.tolist() and length==64 and not extra
            return z,None
    data=SimpleNamespace(roots=idx.tolist(),targets=MockTargets(),gold=gold,seq=[[1,2,3]]*(n+9))
    vals,perm,_=c.design.schedule((z[:,1]-z[:,0]).numpy(),gold[idx],[3]*n)
    reference={'arrays_float32_sha256':[c.target_hash(q) for q in vals],
               'permutation_int64_sha256':c.hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest()}
    tbl=c.get_targets(data,reference)
    for arm,q in zip(c.VARIANTS,vals):
        assert np.array_equal(tbl[arm][idx].numpy(),q.astype('f4')) and torch.isnan(tbl[arm][n:]).all()
    reference['permutation_int64_sha256']='drift'
    with pytest.raises(ValueError,match='rotation'):c.get_targets(data,reference)


def test_full_toy_branch_queue_and_partial_freeze_guard(tmp_path,monkeypatch):
    from zipfile import ZipFile
    cfg,d,_,oldplan=toy();old=c.engine.Layout(expanded=4,roots=4,stride=2,root_stride=1,per_pass=4,root_pass=1)
    layout=c.RootLayout(roots=4,root_pass=1);plans={seed:oldplan[4:] for seed in c.SEEDS}
    targets={k:torch.linspace(.05+i*.02,.8+i*.02,len(d.gold)) for i,k in enumerate(c.VARIANTS)}
    parent=tmp_path/'parent';primary=tmp_path/'primary';primary.mkdir();(primary/'receipt.json').write_text('{}')
    origin={}
    for seed in c.SEEDS:
        m=c.engine.Engine(cfg,old,seed,'replay');advance(m,d,oldplan,4);st=m.snapshot('toy')
        p=parent/'arms'/f'{seed}-replay'/'step-4830';p.mkdir(parents=True);torch.save(st,p/'state.pt');(p/'record.json').write_text('{}')
        initial=c.digest([c.engine.module_hash(m.student.state_dict()),c.engine.module_hash(m.head.state_dict())])
        advance(m,d,oldplan,8)
        origin[str(seed)]=dict(initial=initial,state=c.sha256(p/'state.pt'),record=c.sha256(p/'record.json'),
             plan=c.digest(plans[seed]),trace={str(k):c.digest(m.trace[4:4+k]) for k in layout.boundaries},
             final_rng=c.engine.tensor_hash(torch.get_rng_state()))
    (parent/'freeze.json').write_text('{}')
    spec={'origin':origin,'toy':True}
    a=SimpleNamespace(stage='protocol',out=tmp_path/'study',run=parent,primary=primary,cache=tmp_path/'cache',
                      config=tmp_path/'config'/'v.json',freeze_sha='f',receipt_sha='r')
    real=c.RootEngine
    monkeypatch.setattr(c,'LAYOUT',layout);monkeypatch.setattr(c,'RootEngine',lambda *args:real(*args,layout=layout,origin=4))
    monkeypatch.setattr(c,'verify_inputs',lambda args:(spec,d,cfg,targets,plans))
    monkeypatch.setattr(c,'SOURCES',('confidence_root.py',))
    c.execute(a);a.protocol_sha=c.sha256(a.out/'protocol.json');a.package=tmp_path/'review.zip'
    with ZipFile(a.package,'w') as z:
        z.writestr('protocol.json',c.encoded(spec));z.writestr('confidence-v1/confidence_root.py',(c.HERE/'confidence_root.py').read_bytes())
    a.package_sha=c.sha256(a.package);a.stage='freeze'
    with pytest.raises(ValueError,match='missing'):c.execute(a)
    a.stage='fit';c.execute(a)
    assert not (a.out/'freeze.json').exists()
    a.stage='freeze';c.execute(a)
    assert len(c.read(a.out/'freeze.json')['arms'])==9
    with pytest.raises(ValueError,match='frozen'):c.execute(a)
