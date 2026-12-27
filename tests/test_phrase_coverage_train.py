from types import SimpleNamespace
import pytest
import torch
from cpu_sentiment import phrase_coverage_cache as cache,phrase_coverage_train as m


def test_current_study_has_only_both_source_arms():
    assert m.ARMS==('old','broad')
    assert len(cache.OLD)==64 and len(cache.SELECT)==64 and cache.OLD!=cache.SELECT


def test_gold_target_graph_equal_old_control():
    cfg={'gold_target_margin':5.,'temperature':2.5,'teacher_margin_cap':5.}
    labels=torch.tensor([0,1]);teacher=torch.tensor([[1.,-1.],[-.5,.5]])
    a=torch.tensor([[.2,-.3],[-.1,.4]],requires_grad=True)
    b=a.detach().clone().requires_grad_()
    gold,teach=m.old.target_losses(a,labels,teacher,cfg);past=1.0*gold+0.0*teach
    gold2,teach2=m.old.target_losses(b,labels,teacher,cfg);now=1.0*gold2+0.0*teach2
    past.backward();now.backward()
    assert torch.equal(past,now) and torch.equal(a.grad,b.grad)


def test_fit_guard_rejects_scoring_started(tmp_path):
    (tmp_path/'dev-opened.json').write_text('{}')
    with pytest.raises(ValueError):m.h.ensure_fit_allowed(tmp_path)


def test_cohort_hash_checks_row_identity():
    rows=[m.cache.Row('train:1','example',0)]
    assert cache.rowdigest(rows)!=cache.rowdigest([cache.Row('train:1','example',1)])
