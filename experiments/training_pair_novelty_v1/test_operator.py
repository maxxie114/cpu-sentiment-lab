"""Synthetic arrays, not the historical outputs."""
import unittest,math,copy
import numpy as np
import join as j
import cohorts as c
import aggregates as ag
from anchors import FOLDS,SEEDS,METHODS,name

class TestOperator(unittest.TestCase):
    def fixture(self):
        ix=list(range(10,16));y=np.array([0,1,0,1,1,0]);rng=np.random.default_rng(44)
        net={'rc':{'marker':'m'},'fr':{'models':{}}};raw={};records={}
        for seed in SEEDS:
            for method in METHODS:
                k=name('1',seed,method);net['fr']['models'][k]=k;z=rng.normal(size=(len(y),2));z[0]=0;p=z.argmax(1);m=z[:,1]-z[:,0]
                raw[k]=dict(arm=k,marker='m',indices=c.commit(ix),model=k,n=len(y),correct=int((p==y).sum()),predictions=p.tolist(),logits=z.tolist(),cross_entropy=float(np.logaddexp(0.,(1-2*y)*m).mean()))
                records[k]=j.endpoint(raw[k],k,net,y,ix)
        return ix,y,net,raw,records
    def test_strict_tie(self):
        ix,y,net,raw,x=self.fixture();self.assertTrue(all(t[0][0]==1 for t in x.values()))
    def test_corrupt_row(self):
        ix,y,net,raw,x=self.fixture();k=next(iter(raw));r=raw[k]
        for edit in [dict(indices='other'),dict(model='wrong'),dict(marker='bad'),dict(arm='0-601-aligned'),dict(predictions=[False]+r['predictions'][1:]),dict(predictions=[1]+r['predictions'][1:]),dict(logits=[[math.nan,0.]]+r['logits'][1:]),dict(correct=42),dict(cross_entropy=7.)]:
            with self.assertRaises(ValueError):j.endpoint(dict(r,**edit),k,net,y,ix)
    def test_scalar(self):
        _,y,_,raw,data=self.fixture();groups=dict(full=dict(higher=[1,2,3],lower=[0,4,5]),balanced=dict(higher=[1,2],lower=[0,4]))
        r={k:{v:j.cell(data,'1',ids) for v,ids in d.items()} for k,d in groups.items()};self.assertLess(j.scalar_replay('1',y,raw,groups,r),1e-12)
        r['full']['higher']['patterns']['uniform']={'00':999}
        with self.assertRaisesRegex(ValueError,'scalar switches'):j.scalar_replay('1',y,raw,groups,r)
    def example(self,a,b):
        return {k:{'full':{s:{'patterns':{c:v for c in ag.CONTROLS}} for s,v in [('higher',a),('lower',b)]}} for k in FOLDS}
    def test_interaction_sign(self):
        a,b={'++':3},{'--':3};r=j.distributions(self.example(a,b))['uniform'];self.assertEqual(r,dict(higher=[24,24],lower=[-24,-24],interaction=[48,48]))
    def test_same_start_pair(self):
        r=j.distributions(self.example({'-+':3},{'+-':3}));self.assertEqual(r['rotated']['interaction'],[0,0])
    def test_unequal(self):
        with self.assertRaisesRegex(ValueError,'equal sample'):j.distributions(self.example({'++':4},{'--':5}))
    def test_numerical_agreement(self):
        a={'-0':3,'0+':8,'00':15,'++':3};b={'-+':12,'0-':8,'00':9};r=j.distributions(self.example(a,b));u=ag.step_pmf([a]*4);v=ag.step_pmf([b]*4)
        for name,law in [('higher',u),('lower',v),('interaction',ag.difference(u,v))]:self.assertEqual(r['uniform'][name],ag.net_limits(law))
