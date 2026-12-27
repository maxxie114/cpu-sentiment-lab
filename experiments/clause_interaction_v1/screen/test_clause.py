from types import SimpleNamespace
import time
import numpy as np
import torch,pytest
import clause_data as cd
import clause_metrics as cm
import clause_run as cr

def words(i):return [104+i,500,503,505,506]

def test_templates():
    n,p=words(0),words(1);a,b,c,d=cd.stimuli(n,p);assert sorted(a)==sorted(b) and sorted(c)==sorted(d) and a[7]==2021 and c[7]==2348
    assert a[1:6]==b[8:13]==n and a[8:13]==b[1:6]==p

@pytest.mark.parametrize('bad',[[2021],[102],[2348],[1012]])
def test_filter(bad):
    if bad==[102]:
        with pytest.raises(ValueError):cd.core([101]+words(2)+bad+[1012,102])
    else:assert cd.core([101]+words(2)+bad+[1012,102]) is None
    with pytest.raises(ValueError):cd.stimuli(words(1)+bad,words(2)+[106])

def test_pairing_and_order():
    rows=[(j,[101]+words(j)+[1012,102],j%2) for j in range(11)];a,n=cd.make_pairs(rows);b,m=cd.make_pairs(reversed(rows));assert (a,n)==(b,m) and len(a)==5 and n==11
    assert all(i%2==0 and j%2==1 for _,i,j,_,_ in a)
    with pytest.raises(ValueError):cd.make_pairs(rows+[rows[0]])

def test_reject_repeated():
    a=cd.stimuli(words(1),words(2))
    with pytest.raises(ValueError):cd.guard(a,{tuple(a[3])})
    with pytest.raises(ValueError):cd.guard(a+a,set())

def matrix(v):
    raw=np.zeros((len(v),4,2),dtype='f4');raw[:,:,1]=v;return raw

def test_bag_and_position_cancel():
    z=matrix([[2,2,1,1],[3,1,3,1]]);s,i=cm.vector(z);assert (i==0).all() and s['interaction']['zero']==2

def test_dependency_direction():
    z=matrix([[2,-2,-2,2],[-2,2,2,-2]]);s,i=cm.vector(z);assert i[0]>0 and i[1]==-i[0] and s['both_expected']==1

def test_gate_equality():
    t={'interaction':{'mean':.1,'positive':7}};assert cm.decision(t,10,.05)['eligible'];assert not cm.decision(t,11,.05)['eligible'];assert not cm.decision(t,10,.049)['eligible']

def test_independent_arithmetic_and_tampering():
    a,b=np.random.default_rng(1).normal(size=(2,111,4,2)).astype('f4');q=cm.results(a,b);assert cm.audit(a,b,q)['logit_vectors']==888
    q['contrast']['median']+=1
    with pytest.raises(ValueError):cm.audit(a,b,q)

def test_bad_response():
    q=matrix([[1,2,3,4]]);q[0,0,0]=np.nan
    with pytest.raises(ValueError):cm.vector(q)

def test_no_repeat(tmp_path):
    (tmp_path/'private').mkdir()
    with pytest.raises(ValueError,match='repeat'):cr.screen(SimpleNamespace(out=tmp_path),{},[])

def test_excludes_reserve(tmp_path):
    spec={'roster':{'training_pairs':1,'training_digest':cd.digest([[1]]*4)}}
    with pytest.raises(ValueError,match='roster'):cr.screen(SimpleNamespace(out=tmp_path),spec,[[2]]*4)
    assert not (tmp_path/'private').exists()

def test_order_and_deadline():
    class M(torch.nn.Module):
        def forward(self,x,mask):return torch.stack((x[:,1],mask.sum(1)),1).float()
    m=M().eval();seq=[[101,106+j]+[505]*(j%5)+[102] for j in range(40)]
    v=cr.infer(seq,m,'student',time.monotonic()+30);assert v.reshape(-1,2)[:,0].tolist()==list(range(106,146))
    with pytest.raises(ValueError,match='budget'):cr.infer(seq,m,'student',0.)
