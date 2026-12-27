import math,time,copy,itertools
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZipFile
import numpy as np,pytest,torch
from safetensors.torch import save_file
import interaction as I
import fit_interaction as f
import score_interaction as s
from frozen_cache import sha256,digest,encoded,read
from engine import tensor_hash,module_hash
from test_engine import check_same


def small():
    arch=dict(vocab_size=256,width=16,layers=2,heads=2,max_len=12,dropout=.11);I.seed_all(29);src=I.WordPieceTransformer(**arch).state_dict()
    gold=[([101,i+104,205,102],i%2) for i in range(8)];synth=[[[101,108+i,140+k,102] for k in range(4)] for i in range(6)]
    t=torch.randn(6,4,2);return arch,gold,synth,t,src

def test_factor_formula_and_orthogonality():
    z=torch.randn(20,4);b=I.projection(z);h=z.new_tensor(I.SIGNS);torch.testing.assert_close(h@h.T,4*torch.eye(4));torch.testing.assert_close(b@h,z);torch.testing.assert_close(b[:,3],(z[:,0]-z[:,1]-z[:,2]+z[:,3])/4)

def test_unaltered_bag_and_order_effects():
    for row in ([1.,1.,-1.,-1.],[1.,-1.,1.,-1.],[1.,1.,1.,1.]):
        y=torch.tensor(row).reshape(1,4,1).repeat(1,1,2);y[:,:,0]=0.;z=torch.randn(1,4,2)
        torch.testing.assert_close(I.objective(z,y,'true'),I.objective(z,y,'null'))

def test_difference_only_interaction():
    x=torch.tensor([[[0.,1.],[0.,-1.],[0.,-1.],[0.,1.]]]);before=x.clone();z=x.clone().requires_grad_();a=I.objective(z,x,'true');b=I.objective(z,x,'null');assert a.item()==0 and b.item()>0
    b.backward();assert z.grad.abs().sum()>0 and torch.equal(x,before)

def test_parseval():
    y=torch.randn(17,4,2);x=torch.randn_like(y);v=lambda a:torch.tanh((a[:,:,1]-a[:,:,0])/5)
    torch.testing.assert_close(I.objective(x,y,'true'),((v(x)-v(y))**2).mean())

@pytest.mark.parametrize('bad',['mode','shape','finite','detached'])
def test_guards(bad):
    x=torch.randn(6,4,2);y=x.clone();arm='true'
    if bad=='mode':arm='other'
    if bad=='shape':y=y[:4]
    if bad=='finite':y[0,0,0]=torch.nan
    if bad=='detached':y.requires_grad_()
    with pytest.raises(ValueError):I.objective(x,y,arm)

def test_exact_coverage_and_rate():
    for n in (5479,1133):
        x=[i%23 for i in range(n)];p=I.batches(x,71,1);assert len(p)==71 and sorted(itertools.chain.from_iterable(p))==list(range(n));assert p==I.batches(x,71,1) and p!=I.batches(x,71,2)
    assert I.rate(0)==I.LR/20 and I.rate(19)==I.rate(20)==I.LR and I.rate(283)==pytest.approx(I.LR*.2)
    with pytest.raises(ValueError):I.rate(284)

def test_resume_bitwise_and_unique_traces(monkeypatch):
    monkeypatch.setattr(I,'STEPS',2);arch,gold,x,t,w=small();states=[]
    for arm in ('true','null'):
        name='557-'+arm;model,opt=I.make(arch,w);tr=[];stats=[]
        for j in range(4):
            a,b=I.update(model,opt,arm,557,j,gold,x,t,([0,1,2],[1,2]));tr.append(a);stats.append(b)
            if j==1:saved=copy.deepcopy(I.freeze_state(model,opt,name,'bind',2,tr,stats))
        frozen=copy.deepcopy(I.freeze_state(model,opt,name,'bind',4,tr,stats));states.append(frozen);assert torch.equal(w['tokens.weight'],model.tokens.weight)
        m,o=I.make(arch,w);tr2,stats2=I.restore(m,o,saved,name,'bind',2)
        for j in range(2,4):
            a,b=I.update(m,o,arm,557,j,gold,x,t,([0,1,2],[1,2]));tr2.append(a);stats2.append(b)
        check_same(frozen,I.freeze_state(m,o,name,'bind',4,tr2,stats2))
        saved['frozen']='different'
        with pytest.raises(ValueError):I.restore(*I.make(arch,w),saved,name,'bind',2)
    assert states[0]['trace']==states[1]['trace'] and module_hash(states[0]['trainable'])!=module_hash(states[1]['trainable'])

def test_clock(tmp_path):
    (tmp_path/'0000.open').write_bytes(encoded(dict(prior=0.,binding='q',max_s=105.)));assert f.clock(tmp_path,'q')==(105.,1)
    with pytest.raises(ValueError):f.clock(tmp_path,'z')
    (tmp_path/'0000.closed').write_bytes(encoded(dict(opening=sha256(tmp_path/'0000.open'),elapsed=105.01)))
    with pytest.raises(ValueError):f.clock(tmp_path,'q')

def fake():
    keys=[str(i) for i in range(32)];y=[i%2 for i in range(32)];r={}
    for k in sorted(s.KEYS):
        z=torch.randn(32,2);r[k]=s.ev.cache_record(k,'h',z,y,'m')
    del r['parent']['logits'];return keys,y,r

def test_resampling():
    k,y,r=fake();v=s.scores(k,y,r,251);a=s.audit_metrics(k,y,r,v,251);assert a['checked']==160 and a['reused']==32
    v['contrasts']['true_minus_null']['interval'][0]+=.01
    with pytest.raises(ValueError):s.audit_metrics(k,y,r,v,251)

def test_integer():
    k,y,r=fake();v=s.scores(k,y,r,251);r['parent']['predictions'][0]=False
    with pytest.raises(ValueError):s.audit_metrics(k,y,r,v,251)

def test_direction():
    x={k:dict(n=2,predictions=[0,int(k.endswith('true'))],correct=1+int(k.endswith('true')),cross_entropy=.2) for k in s.KEYS}
    r=s.scores(['a','b'],[0,1],x,10)['contrasts'];assert r['true_minus_null']['mean']==r['true_minus_parent']['mean']==.5 and r['null_minus_parent']['mean']==0

def test_synthetic_pipeline(tmp_path,monkeypatch):
    arch,gold,x,t,w=small();monkeypatch.setattr(I,'STEPS',2);monkeypatch.setattr(I,'TOTAL',4);monkeypatch.setattr(f.shutil,'disk_usage',lambda *_:SimpleNamespace(free=3_000_000_000))
    plans={str(k):[([0,1,4,5],[0,1,2]),([2,3,6,7],[3,4,5])]*2 for k in I.SEEDS};hold=[x[0]]*284;ctx=gold,x,hold,t,w,plans
    parent=tmp_path/'parent';out=tmp_path/'run';out.mkdir();d=parent/'arms'/'p'/'bundle';d.mkdir(parents=True);save_file(w,str(d/'model.safetensors'))
    a=SimpleNamespace(out=out,cache=tmp_path/'cache',screen=tmp_path/'screen',parent=parent,teacher=tmp_path/'teacher',sst=tmp_path/'sst',stage='fit',pin='pin',freeze=None)
    spec=dict(schedules={k:digest(v) for k,v in plans.items()},arch=arch,origin=module_hash(w),parent_model=sha256(d/'model.safetensors'),frozen_embedding=tensor_hash(w['tokens.weight']),checkpoints=[2,4],reserved_digest=digest([u for z in hold for u in z]),anchor='p',scope='test')
    monkeypatch.setattr(f,'prepare',lambda a:(spec,ctx));monkeypatch.setattr(f,'package',lambda a,spec:None);(out/'protocol.json').write_bytes(encoded(spec))
    with pytest.raises(ValueError,match='freeze required'):s.evaluate(a)
    a.stage='freeze'
    with pytest.raises(ValueError,match='missing'):f.execute(a)
    a.stage='fit';f.execute(a)
    with pytest.raises(ValueError,match='all complete'):f.execute(a)
    a.stage='freeze';f.execute(a);a.freeze=sha256(out/'freeze.json')
    with pytest.raises(ValueError,match='frozen'):f.execute(a)
    y=[j%2 for j in range(872)];seq=[[101,104+i%23,102] for i in range(872)];keys=[str(i) for i in range(872)];cnt=[];reserved=[]
    monkeypatch.setattr(f,'TOKEN',digest(seq));monkeypatch.setattr(s.ev,'inputs',lambda *_:(seq,keys,y));monkeypatch.setattr(s,'original',lambda *_:dict(n=872,predictions=[0]*872,correct=436,cross_entropy=.9))
    monkeypatch.setattr(s,'load_teacher',lambda *_:(None,None))
    def synth(inp,model,mode,limit):reserved.append(mode);return np.random.default_rng(len(reserved)).normal(size=(284,4,2)).astype('f4')
    def predict(model,inp):cnt.append(1);return torch.randn(len(inp),2)
    monkeypatch.setattr(s.I.cr,'infer',synth);monkeypatch.setattr(s.ev,'predict',predict);a.stage='score';s.evaluate(a);assert len(cnt)==4 and reserved==['teacher']+['student']*5
    with pytest.raises(ValueError,match='repeated'):s.evaluate(a)
    a.stage='audit';a.receipt=sha256(out/'dev/receipt.json');s.evaluate(a);assert len(cnt)==4 and len(reserved)==6 and read(out/'dev/audit.json')['checked']==4360
    v=out/'arms/557-true/step-0002/state.pt';v.write_bytes(v.read_bytes()[:-1])
    with pytest.raises(ValueError):f.queue(a,spec,ctx)

def test_corrupt_public_copy(tmp_path):
    p=tmp_path/'protocol.json';p.write_bytes(encoded({'a':1}));z=tmp_path/'pub.zip'
    with ZipFile(z,'x') as q:q.writestr('protocol.json',encoded({'a':2}))
    x=SimpleNamespace(pin=sha256(p),out=tmp_path,archive=z,archive_sha=sha256(z))
    with pytest.raises(ValueError,match='package lock'):f.package(x,{'a':1})
