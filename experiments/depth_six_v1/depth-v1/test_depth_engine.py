"""Synthetic tests. No SST, teacher, dev, or deployed artifacts."""
import copy
import torch
import pytest
import engine
from test_engine import toy, advance, check_same
from depth_engine import DepthEngine, Insert, SHARED, stream
from cpu_sentiment.repr_model import WordPieceTransformer


def setup(seed=503):
    cfg,d,l,plan=toy();cfg['arch']['layers']=3
    return cfg,d,l,plan,engine.Engine(cfg,l,seed,'replay')


@pytest.mark.parametrize('depth',[4,6])
@pytest.mark.parametrize('seed',[503,509,521])
def test_match_starts_masks_lexical_and_terminal_rng(depth,seed):
    cfg,d,l,p,ref=setup(seed);snap=copy.deepcopy(ref.student.state_dict());before=torch.get_rng_state().clone()
    head=copy.deepcopy(ref.head.state_dict());advance(ref,d,p,l.total);after=torch.get_rng_state().clone()
    m=DepthEngine(cfg,l,seed,depth,ref.start)
    assert torch.equal(before,torch.get_rng_state()) and m.start!=ref.start and cfg['arch']['layers']==3
    check_same(head,m.head.state_dict());assert len(m.student.layers)==depth
    for k,v in snap.items():
        t=k.split('.')
        if t[0]=='layers':t[1]=str(SHARED[depth][int(t[1])])
        assert torch.equal(v,m.student.state_dict()['.'.join(t)])
    new=[b for b in m.student.layers if isinstance(b,Insert)]
    init=[engine.module_hash(b.state_dict()) for b in new];assert len(set(init))==depth-3
    advance(m,d,p,l.total);assert m.trace==ref.trace and torch.equal(after,torch.get_rng_state())
    assert all(engine.module_hash(b.state_dict())!=z for b,z in zip(new,init))
    assert {id(x) for x in m.opt.param_groups[0]['params']}=={id(x) for x in m.student.parameters()}


@pytest.mark.parametrize('depth',[4,6])
def test_resume_at_all_boundaries_and_plain_inference(tmp_path,depth):
    cfg,d,l,p,ref=setup();advance(ref,d,p,l.total)
    make=lambda:DepthEngine(cfg,l,503,depth,ref.start)
    direct=make();advance(direct,d,p,l.total);state=direct.snapshot('depth')
    recovered=make();prev=None
    for step in l.boundaries:
        advance(recovered,d,p,step)
        prev=engine.write_checkpoint(tmp_path,recovered,'depth',prev,lambda:1.,lambda:1.)
        torch.randn(100);recovered=make();assert engine.resume(tmp_path,recovered,'depth')==prev
    check_same(state,recovered.snapshot('depth'));assert recovered.trace==ref.trace
    plain=WordPieceTransformer(**recovered.cfg['arch']);plain.load_state_dict(recovered.student.state_dict(),strict=True)
    plain.eval();recovered.student.eval();x,mask=engine.batchize(d.seq[:6])
    with torch.inference_mode():
        assert torch.equal(plain(x,mask),recovered.student(x,mask))


def test_stream_ids_all_unique():
    ids=[stream(s,t,i) for t in range(-1,5082) for s in (503,509,521) for i in range(6)]
    assert len(ids)==len(set(ids)) and min(ids)>6000000 and max(ids)<2**31


def test_guards():
    cfg,d,l,p,ref=setup()
    with pytest.raises(ValueError,match='initialization'):DepthEngine(cfg,l,503,4,'wrong')
    with pytest.raises(ValueError,match='depth'):DepthEngine(cfg,l,503,5,ref.start)
    with pytest.raises(ValueError,match='missing'):Insert(cfg['arch'],503,1)(torch.ones(2,3,16))
    with pytest.raises(ValueError):stream(503,5082,0)


def test_extra_rng_is_exception_safe():
    cfg,_,_,_,_=setup();extra=Insert(cfg['arch'],521,3);extra.update_id=15
    before=torch.get_rng_state().clone()
    with pytest.raises((RuntimeError,AssertionError)):extra(torch.ones(2,3,19))
    assert torch.equal(before,torch.get_rng_state())
