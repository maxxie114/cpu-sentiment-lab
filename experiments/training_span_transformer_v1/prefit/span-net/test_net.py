"""Paired roster, recovery and evaluation tests with artificial examples only."""
import copy,math
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np,pytest,torch
import net_core as c
import net_study as t
import net_eval as e
from frozen_cache import digest,read,sha256,encoded
from test_engine import check_same


def small(monkeypatch):
    arch=dict(vocab_size=190,lexical=8,width=16,layers=1,heads=2,max_len=12,dropout=.1)
    init=c.construct;monkeypatch.setattr(c,'construct',lambda seed:init(seed,arch));monkeypatch.setattr(c,'ARCH',arch)
    monkeypatch.setattr(t.shutil,'disk_usage',lambda *_:SimpleNamespace(free=3_000_000_000))
    x=[[101,104+j,160,102] for j in range(24)];y=[j%2 for j in range(20)];sp=dict(arch=arch,initial={},plans={},folds=[],scope='test')
    for s in c.SEEDS:sp['initial'][str(s)]=c.weights(c.construct(s)[0].state_dict())
    parts=[]
    for k in c.FOLDS:
        hold=list(range(4*k,4*k+4));allowed=[i for i in range(20) if i not in hold];v={'matched_block':allowed+[20,21],'placebo':allowed+[22,23]};lab=[y[i] for i in allowed]+[1,0];lens=[4]*len(lab)
        proof=dict(methods={tag:dict(ordered_hash=c.arrayhash(ix),fit_hash=c.arrayhash(sorted(ix))) for tag,ix in v.items()},labels_digest=c.arrayhash(lab),query_indices=c.arrayhash(hold))
        sp['folds'].append(proof);parts.append(dict(pair=v,labels=lab,lengths=lens,query=hold,proof=proof))
        for s in c.SEEDS:
            sp['plans'][f'{k}-{s}']=dict(epoch_digests=[digest(c.batches(lens,k,s,j)) for j in range(4)],per_epoch=1,steps=4,checkpoints=[2,4])
    return sp,(parts,x,y)

def test_slot_swap_and_y_lengths():
    words=[(106,)*4,(107,)*5,(108,)*4,(109,)*5,(110,)*2];lab=[1,0,1,0,0];drop=dict(matched_block={0,1},placebo={2,3});z=c.slots(words,lab,drop,[0,2],3)
    assert z==dict(matched_block=[0,2,7,5,6],placebo=[0,2,7,3,4])
    with pytest.raises(ValueError):c.slots(words,lab,dict(matched_block={0,3},placebo={2,3}),[0,2],3)
    with pytest.raises(ValueError):c.slots(words,[1,0,0,0,0],drop,[0,2],3)

def test_query_labels_do_not_enter_plans():
    roots=[(104,105,106,107,108),(110,111,112,113),(120,121,122,123)];words=[roots[0][:4],(135,136,137,138)];labels=[0,0];fold=np.array([0,1,2]);y=np.array([0,1,0]);ref=dict(fold=0,n_query=1,n_exposed=1,roots_with_span=1,n_matched=1,methods={p:dict(n_fit=3,fit_hash=c.arrayhash([1,2,4-i])) for i,p in enumerate(c.POLICIES)})
    a=c.make_fold(roots,y,fold,words,labels,0,ref);y[0]=1;b=c.make_fold(roots,y,fold,words,labels,0,ref);assert a==b
    ref['methods']['matched_block']['fit_hash']='wrong'
    with pytest.raises(ValueError):c.make_fold(roots,y,fold,words,labels,0,ref)

def test_schedule():
    lens=[3+i%62 for i in range(3001)];a=c.batches(lens,0,601,0);assert a==c.batches(lens,0,601,0) and a!=c.batches(lens,0,607,0);assert sorted(i for z in a for i in z)==list(range(3001));assert c.rate(99,100)==pytest.approx(c.RATE*.2)
    with pytest.raises(ValueError):c.rate(100,100)

def test_model_shape_and_padding(monkeypatch):
    small(monkeypatch);m,_=c.construct(601);m.eval();a=torch.tensor([[101,124,102]]);b=torch.tensor([[101,124,102,0,0]])
    with torch.no_grad():torch.testing.assert_close(m(a,a!=0),m(b,b!=0),atol=1e-6,rtol=1e-5)
    assert m.tokens[0].weight.shape==(190,8) and not torch.count_nonzero(m.tokens[0].weight[0])

def test_memory_admission(tmp_path,monkeypatch):
    monkeypatch.setattr(t.shutil,'disk_usage',lambda *_:SimpleNamespace(free=1))
    with pytest.raises(ValueError):t.admission(tmp_path)

def test_unclosed_charged(tmp_path):
    p=tmp_path/'0000.open';p.write_bytes(encoded(dict(prior=0.,binding='q',maximum=90.)));assert t.clock(tmp_path,'q')==(90.,1)
    with pytest.raises(ValueError):t.clock(tmp_path,'z')
    p.with_suffix('.closed').write_bytes(encoded(dict(opening=sha256(p),elapsed=90.01)))
    with pytest.raises(ValueError):t.clock(tmp_path,'q')

def test_restore_exact(tmp_path,monkeypatch):
    sp,(parts,x,y)=small(monkeypatch);name=c.NAMES[0];direct=tmp_path/'base';continued=tmp_path/'resumed';t.fit(direct,'test',name,sp,parts,x,None);t.fit(continued,'test',name,sp,parts,x,None,1);torch.rand(17)
    assert not (continued/'done.json').exists();t.fit(continued,'test',name,sp,parts,x,None)
    def end(p):return torch.load(p/'step-0004/state.pt',map_location='cpu',weights_only=True)
    check_same(end(direct),end(continued));t.verify(continued,'test',name,sp)
    with pytest.raises(ValueError,match='finished'):t.fit(continued,'test',name,sp,parts,x,None)

@pytest.mark.parametrize('fault',['labels','ordered','query','plan','trace'])
def test_reject_fit_drift(fault,tmp_path,monkeypatch):
    sp,(parts,x,y)=small(monkeypatch);name=c.NAMES[0];ref=None
    if fault=='labels':parts[0]['labels'][0]=1-parts[0]['labels'][0]
    if fault=='ordered':parts[0]['pair']['matched_block'].reverse()
    if fault=='query':parts[0]['query'][0]=5
    if fault=='plan':sp['plans']['0-601']['epoch_digests'][0]='bad'
    if fault=='trace':ref=['bad']*4
    with pytest.raises(ValueError):t.fit(tmp_path,'test',name,sp,parts,x,ref)
    assert not list(tmp_path.glob('step-*'))

def fake(monkeypatch):
    sp,(parts,x,y)=small(monkeypatch);r={};g=torch.Generator().manual_seed(372)
    for name in c.NAMES:
        k,s,v=c.split(name);ix=parts[k]['query'];r[name]=e.make_record(torch.randn(4,2,generator=g),[y[i] for i in ix],'ep',name,'marker',ix)
    return parts,y,r

def test_audit(monkeypatch):
    z,y,r=fake(monkeypatch);q=e.compute(z,y,r,271);a=e.audit(z,y,r,q,271);assert a['decisions']==80

def test_direction(monkeypatch):
    z,y,r=fake(monkeypatch)
    for name,t0 in r.items():
        k,s,v=c.split(name);correct=v=='placebo';t0.update(correct=4 if correct else 0,predictions=[y[i] if correct else 1-y[i] for i in z[k]['query']])
    q=e.compute(z,y,r,8);assert q['mean']==1. and q['interval']==[1.,1.] and q['sd']==0

@pytest.mark.parametrize('fault',['missing','argmax','integer','crossentropy','bootstrap','paired','coverage'])
def test_invalid_analysis(fault,monkeypatch):
    z,y,r=fake(monkeypatch);rep=e.compute(z,y,r,133);v=r[c.NAMES[0]]
    if fault=='missing':del r[c.NAMES[-1]]
    if fault=='argmax':v['logits'][1].reverse()
    if fault=='integer':v['predictions'][0]=True
    if fault=='crossentropy':v['cross_entropy']+=.05
    if fault=='bootstrap':rep['interval'][1]+=.005
    if fault=='paired':rep['by_seed'][0]['lost']+=1
    if fault=='coverage':z[0]['query'][0]=5
    with pytest.raises(ValueError):e.audit(z,y,r,rep,133)

def test_synthetic_all_folds(tmp_path,monkeypatch):
    sp,ctx=small(monkeypatch);out=tmp_path/'trial';a=SimpleNamespace(cache=tmp_path/'input',out=out,stage='lock',freeze=None,pin=None,limit=2)
    monkeypatch.setattr(t,'prepare',lambda a:(sp,ctx));t.execute(a);a.pin=sha256(out/'protocol.json');a.package=tmp_path/'test.zip'
    with ZipFile(a.package,'x') as z:
        z.writestr('protocol.json',encoded(sp))
        for k in t.CODE:z.writestr('span-net/'+k,(t.HERE/k).read_bytes())
    a.package_sha='bad';a.stage='fit'
    with pytest.raises(ValueError,match='digest'):t.execute(a)
    a.package_sha=sha256(a.package);t.execute(a);assert len(list(out.glob('arms/*/done.json')))==2
    a.stage='freeze'
    with pytest.raises(ValueError):t.execute(a)
    with pytest.raises(ValueError,match='freeze'):e.evaluate(a)
    a.stage='fit';a.limit=20;t.execute(a);assert len(list(out.glob('arms/*/step-*/state.pt')))==40
    with pytest.raises(ValueError,match='complete'):t.execute(a)
    a.stage='freeze';t.execute(a);a.freeze=sha256(out/'freeze.json');a.stage='score';calls=[];original=e.predict
    def pred(m,x,ix):calls.append(tuple(ix));return original(m,x,ix)
    monkeypatch.setattr(e,'predict',pred);e.evaluate(a);assert len(calls)==20 and len(set(calls))==5
    with pytest.raises(ValueError,match='opened'):e.evaluate(a)
    a.receipt=sha256(out/'scores/receipt.json');a.stage='audit';e.evaluate(a);assert len(calls)==20 and read(out/'scores/audit.json')['decisions']==80
    q=out/'arms'/c.NAMES[0]/'step-0002/state.pt';q.write_bytes(q.read_bytes()[:-1]);
    with pytest.raises(ValueError,match='chain'):t.queue(a,sp,ctx)
