"""Synthetic cases only; no original corpus or checkpoints."""
import numpy as np,pytest,hashlib,math
from scipy import sparse
import analyze as a
import linear as l
import nb_trial as s

def test_direction():
    assert l.ids((104,105))!=l.ids((105,104));assert len(l.ids((104,104,104)))==2;assert len(l.ids((104,)))==1

def test_no_cross_row():
    rows=[(105,106),(107,108),(105,105,106)];k,p=l.raw(rows);v,x,u=l.build(k,p,np.arange(3));assert l.BASE*107+107 not in v and not u and np.all(x.data==1)

def test_fit_only():
    k,p=l.raw([(110,111),(110,),(109,),(111,110)]);v,x,u=l.build(k,p,np.array([0,1]));_,q,w=l.build(k,p,np.array([2,3]),v);assert u==0 and w==2 and q[0].nnz==0 and q[1].nnz==2 and 109 not in v
    _,z,_=l.maps(x,q,np.array([1,0]),'plain');assert z[0].nnz==1 and z[0,-1]==1

def test_ratio_hand():
    x=sparse.csr_matrix([[1.,1.,0.],[1.,0.,0.],[0.,0.,1.]]);y=np.array([1,1,0]);z,_,_=l.maps(x,x,y,'ratio');a=np.log(np.array([3,2,1])/6)-np.log(np.array([1,1,2])/4);b=a[:2]/np.linalg.norm(a[:2]);np.testing.assert_allclose(z.toarray()[0],[*b,0.,1.]);assert z[2,2]==-1

def test_empty_ratio():
    x=sparse.csr_matrix([[1.,1.],[1.,1.]]);m,_,_=l.maps(x,x,np.array([0,1]),'ratio');assert m.nnz==2

def test_bad_feature():
    with pytest.raises(ValueError):l.ids([101,105,102])
    with pytest.raises(ValueError):l.maps(sparse.eye(2),sparse.eye(2),np.array([0,1]),'fake')

def test_intercept_penalty():
    x=sparse.csr_matrix(np.ones((10,1)));y=np.array([0]*2+[1]*8);q,r,j=l.fit(x,x[:1],y);assert abs(10/(1+np.exp(-q[0]))-8+.25*q[0])<1e-8 and q[0]<math.log(4) and abs(q[0]-r[0])<1e-6

def test_no_decision_tie_on_fit():
    x=sparse.csr_matrix(np.ones((10,1)));y=np.array([0,1]*5)
    with pytest.raises(ValueError,match='unresolved'):l.fit(x,x[:1],y)

def test_solvers():
    rng=np.random.default_rng(54);x=sparse.csr_matrix(rng.binomial(1,.15,size=(260,410)).astype(float));y=rng.integers(0,2,size=260);x,z,_=l.maps(x,x[:20],y,'ratio');q,w,d=l.fit(x,z,y);assert d['max_margin_gap']<1.e-4 and d['min_abs_margin']>d['margin_bound'];np.testing.assert_array_equal(q>0,w>0)

def sample():
    gen=np.random.default_rng(717);panels=[]
    for j in range(5):
        y=gen.integers(0,2,size=j+5);n=len(y);m=gen.normal(size=(n,2));x={pol:{k:gen.normal(size=n) for k in s.METHODS} for pol in s.POL}
        if not j:x[s.POL[1]]=x[s.POL[0]]
        panels.append((x,m,y))
    return panels

def test_probabilities():
    x={'ratio':np.array([4.,-2.,0.]),'plain':np.zeros(3)};m=np.array([[-4.,-1.],[1.,2.],[0.,-1.]]);y=np.array([1,0,1]);h,loss,p=a.view(x,m,y);assert not p['ratio_pool'][0,0] and not p['ratio_pool'][1,1] and p['ratio_pool'][0,1]
    assert loss['ratio_pool'][0,0]==pytest.approx(math.log(2)) and loss['ratio_pool'][0,1]==pytest.approx(-math.log((1/(1+math.exp(-4))+1/(1+math.exp(1)))/2))

def test_pairing():
    x=a.paired(np.array([[1,-1],[0,1]]));assert x==dict(n=4,fixed=2,lost=1,difference=.25)

def test_audit():
    panel=sample();q,h=a.make(panel,272);v=a.audit(panel,q,h,272);assert v['intervals']==12 and v['roots']==35 and q['changed']['student']==0 and q['policies']['purged']['all']['methods']['plain']['n']==35

def test_gate():
    def decision(n):
        m=dict(fixed=n,lost=0,n=12094,starts={k:dict(fixed=1,lost=0) for k in ['601','607']},ce_change=-.1,difference=n/12094);r={'all':{'pairs':{a.KEYS[0]:m,a.KEYS[3]:{'difference':.02}}},'folds':[{'pairs':{a.KEYS[0]:m}}]*5};return a.criteria({k:r for k in s.POL})
    assert not decision(120)['net'] and all(decision(121).values())

@pytest.mark.parametrize('fault',['boot','lost','method','pattern','gate','sensitivity','scope'])
def test_mutations(fault):
    panel=sample();q,h=a.make(panel,179);z=q['policies']['matched_block']['all'];k=a.KEYS[0]
    if fault=='boot':z['pairs'][k]['interval'][1]+=.05
    if fault=='lost':z['pairs'][k]['starts']['601']['lost']+=1
    if fault=='method':z['methods']['ratio']['correct']-=1
    if fault=='pattern':h['purged'][1][k]={'00':1}
    if fault=='gate':q['consider_transfer']=not q['consider_transfer']
    if fault=='sensitivity':q['changed']['student']+=1
    if fault=='scope':q['rng']+=1
    with pytest.raises(ValueError):a.audit(panel,q,h,179)

def test_repeat(tmp_path,monkeypatch):
    g=np.random.default_rng(21);rows=[tuple(g.integers(105,123,size=int(g.integers(2,7))).tolist()) for _ in range(80)];y=g.integers(0,2,size=80);x=np.arange(70);jobs={l.bytes_hash(x):(x,np.arange(70,80),0)}
    z=s.runfits(tmp_path,jobs,rows,y,'s');monkeypatch.setattr(s,'fit',lambda *_:pytest.fail('duplicate fit'));assert s.runfits(tmp_path,jobs,rows,y,'s')==z
    file=next(tmp_path.glob('*/plain/score.npy'));file.write_bytes(file.read_bytes()[:-1]);
    with pytest.raises(ValueError,match='digest'):s.runfits(tmp_path,jobs,rows,y,'s')
