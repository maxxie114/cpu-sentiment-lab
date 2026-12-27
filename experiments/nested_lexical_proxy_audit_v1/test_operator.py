"""Synthetic data only; requires NumPy."""
import unittest,math
import numpy as np
from measure import signs,direction,magnitude,accounting,spectrum
from cached_inputs import validate_student,validate_solver
from summaries import quantiles
from anchors import METHODS,VIEWS
class Toy(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[-1.,1.],[0.,-3.],[1.,-1.],[1.,0.]])
        self.s=dict(aligned=self.a,rotated=-self.a,uniform=self.a.copy())
        self.p=dict(ratio=np.array([1.,-1.,1.,-1.]),plain=np.array([1.,-1.,-1.,1.]))
        self.y=np.array([1,1,1,0])
    def test_mask(self):
        d=direction(self.s,self.p);self.assertEqual(d['disagree'],2);self.assertEqual(d['patterns']['rotated']['specificity'],{'00':2,'+-':1,'-0':1})
    def test_agree(self):
        d=direction(self.s,dict.fromkeys(VIEWS,self.p['ratio']));self.assertEqual(d['patterns']['rotated']['specificity'],{'00':4})
    def test_no_change(self):self.assertEqual(direction(self.s,self.p)['patterns']['uniform']['ratio'],{'00':4})
    def test_tie(self):
        a=direction(self.s,self.p);self.assertEqual(a['agreement']['ratio']['aligned'],[2,3])
    def test_cosine_rescale(self):
        a=magnitude(self.s,self.p,self.p);b=magnitude({k:3*v for k,v in self.s.items()},self.p,self.p)
        for m in METHODS:
            for seed,z in a[m].items():
                self.assertAlmostEqual(z['mean_abs']*3,b[m][seed]['mean_abs'])
                for q in VIEWS:self.assertAlmostEqual(z['cosine'][q],b[m][seed]['cosine'][q])
    def test_invert_reference(self):
        l=accounting(self.s,self.p,self.y);r=accounting(self.s,self.p,1-self.y)
        for q in VIEWS:self.assertEqual(l[q]['right']['changes']['rotated']['fixes'],r[q]['wrong']['changes']['rotated']['losses'])
    def test_scale_zero(self):
        with self.assertRaises(ValueError):magnitude(dict(self.s,aligned=0*self.a),self.p,self.p)
    def test_numerics(self):
        for v in [[{'++':2},{'--':1}],[{'+-':7,'--':12,'-0':25},{'-+':5,'0+':16}],[{'00':127}]]:self.assertEqual(quantiles(v),spectrum(v))
    def test_binary_cache(self):
        ref=dict(rc=dict(marker='r'),fr=dict(models={'x':'m'}));z=dict(arm='x',indices='i',marker='r',model='m',n=1,correct=1,logits=[[0.,0.]],predictions=[0],cross_entropy=math.log(2));y=np.array([0]);expect=dict(ce=math.log(2),n=1,correct=1)
        def go(t):return validate_student(t,'x','i',ref,y,expect)
        self.assertEqual(go(z)[0],0.)
        for patch in [dict(marker='b'),dict(indices='t'),dict(arm='y'),dict(predictions=[False]),dict(predictions=[1]),dict(logits=[[float('nan'),0.]]),dict(model='w'),dict(correct=0)]:
            with self.assertRaises(ValueError):go(dict(z,**patch))
    def test_bad_lexical(self):
        v=np.array([1.,-1.]);record=dict(numerics=dict(max_margin_gap=0.,min_abs_margin=1.,margin_bound=1e-6));y=np.array([1,0]);expected=dict(n=2,correct=2,ce=math.log1p(math.exp(-1)))
        validate_solver(v,v,record,y,expected)
        for t in (-v,v[:-1],v*float('nan'),v+1.e-7):
            with self.assertRaises(ValueError):validate_solver(v,t,record,y,expected)
