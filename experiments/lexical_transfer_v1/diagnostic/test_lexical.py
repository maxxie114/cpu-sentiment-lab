import pytest,numpy as np,torch
import lexical_audit as a
import verify_lexical as v


def test_no_self_or_duplicate():
    seq=np.array([[101,105,102],[101,104,102],[101,104,102]])
    ids,y=a.anchors(seq,np.array([3,3,3]),np.array([1,0,0]));assert ids.tolist()==[104,105] and y.tolist()==[0,1]
    pair=a.neighbours([[1.,0.],[0.,1.]],y);assert pair['table']==[[0,1],[1,0]] and pair['uniform_other']==0.
    with pytest.raises(ValueError,match='conflicting'):a.anchors(seq,np.array([3]*3),np.array([1,0,1]))

def test_directed_graph_and_expected_agreement():
    out=a.neighbours([[1,0],[3,1],[-1,0]],np.array([0,0,1]));assert out['table']==[[2,0],[1,0]] and out['uniform_other']==1/3
    with pytest.raises(ValueError):a.neighbours([[1,0],[0,0]],np.array([0,1]))

def test_bins_include_limits_and_exclude_specials():
    c=np.array([250]*104+[0,1,3,4,100,101]);assert [z.tolist() for z in a.bands(c).values()]==[[104],[105,106],[107,108],[109]]
    with pytest.raises(ValueError):a.bands(-c)

def test_cosine_and_weights():
    c=np.zeros(112,dtype=np.int64);c[104:]=[0,0,1,3,4,100,101,102];t=torch.tensor([[1.,0.],[0.,1.]]*56);w=t.clone();w[107]*=-1
    z=a.alignment(w,t,c,a.bands(c));assert z['absent']['by_position'] is None and z['absent']['rotated']==0
    assert z['1-3']['cosine']==0. and z['1-3']['by_position']==-.5
    w[105,0]=torch.nan
    with pytest.raises(ValueError):a.alignment(w,t,c,a.bands(c))

def test_rate_and_boundary():
    x=np.ones((5082,3));x[4829,1]=2;x[4830,1]=3;x[-1,1]=9
    assert [r['above_one'] for r in a.passes(x)]==[0]*6+[1,1,0,0,1]
    x[100,-1]=0
    with pytest.raises(ValueError):a.passes(x)
    with pytest.raises(ValueError):a.passes(x[1:])

@pytest.mark.parametrize('err',['pair','graph','geometry','pass','inventory','independent'])
def test_bad_evidence(err):
    r=v.read(v.BASE/'diagnostic.json');q=v.read(v.BASE/'independent.json');x=r['arms']['521-replay']
    if err=='pair':x['rates']='wrong'
    if err=='graph':r['single_piece']['same']-=1
    if err=='geometry':x['alignment']['230']['absent']['cosine']=1.1
    if err=='pass':x['passes'][7]['above_one']=64
    if err=='inventory':r['inventory']['101+']['occurrences']+=1
    if err=='independent':q['max_abs_error']=.1
    with pytest.raises(ValueError):v.verify(r,q)

def test_bad_pin(tmp_path):
    p=tmp_path/'marker';p.write_text('{}')
    with pytest.raises(ValueError,match='pin'):a.bound(p,'0'*64)
