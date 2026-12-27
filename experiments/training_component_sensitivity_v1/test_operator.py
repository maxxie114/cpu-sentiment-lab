"""No private files; exercise grouping and variable-size inference on fixture data."""
import unittest,math
from collections import Counter
import numpy as np
import sensitivity as s

class Toy(unittest.TestCase):
    def setUp(self):self.x=np.array([[1,0,1],[1,-2,0],[4,5,2],[2,1,-2]],dtype='i8')
    def test_draws(self):
        z=s.bootstrap(self.x,2,271);rng=np.random.default_rng(s.RNG);expected=[]
        for _ in range(271):
            ix=rng.integers(4,size=4);expected.append([sum(int(self.x[t,j]) for t in ix) for j in range(3)]+[list(ix).count(2)])
        self.assertTrue(np.array_equal(z,expected))
    def test_reproducible(self):self.assertTrue(np.array_equal(s.bootstrap(self.x,2,65),s.bootstrap(self.x,2,65)))
    def test_denominator(self):
        d=np.array([[4,2,-1,1],[10,2,1,0],[5,0,1,0],[5,0,1,0]],dtype='i8');h,q=s.frequencies(d)
        self.assertEqual(h['rotated'],{'8:2':1,'20:2':1,'10:0':2});self.assertEqual(q['controls']['rotated']['interval'],[0.,.25]);self.assertEqual(q['controls']['uniform']['nonpositive'],1)
    def test_tied_largest(self):
        self.x[3,0]=4
        with self.assertRaisesRegex(ValueError,'largest'):s.bootstrap(self.x,2,13)
    def test_bad_index(self):
        with self.assertRaisesRegex(ValueError,'largest'):s.bootstrap(self.x,1,3)
    def test_out_of_range(self):
        self.x[1,2]=3
        with self.assertRaisesRegex(ValueError,'arithmetic'):s.bootstrap(self.x,2,1)
    def test_omissions(self):
        z=s.omissions(self.x)
        for j,m in enumerate(s.CONTROLS,1):
            a=[]
            for i in range(len(self.x)):
                total=np.delete(self.x,i,axis=0).sum(0);a.append(total[j]/(total[0]*2))
            self.assertEqual(z[m]['minimum'],min(a));self.assertEqual(z[m]['maximum'],max(a));self.assertEqual(z[m]['reaching_one_pp'],sum(t>=.01 for t in a))
    def test_no_denominator(self):
        with self.assertRaises(ValueError):s.omissions(self.x[0:1])
    def test_zero_changes(self):
        self.x[:,1:]=0;z=s.omissions(self.x);self.assertEqual(z['rotated']['ties'],4)
    def test_opposite_starts(self):
        bits=np.array([[[1,0,1],[0,1,0]],[[0,1,0],[0,0,0]]]);q=s.summarize(bits,np.ones_like(bits,dtype='f8'));a=q['changes']['rotated'];self.assertEqual([a['fixed'],a['lost'],a['net']],[1,2,-1])
    def test_cross_fold(self):
        bits=np.array([[[1,0,1],[0,1,0]],[[1,0,0],[1,1,0]],[[1,0,0],[1,0,0]]]);idx=np.array([1,0,1]);d=s.aggregate_groups(idx,bits,[(x,y,None) for x,y in zip(idx.tolist(),bits.tolist())],2);self.assertEqual(d.tolist(),[[1,1,2],[2,2,2]])
    def test_inconsistent_hits(self):
        with self.assertRaisesRegex(ValueError,'aggregation'):s.aggregate_groups(np.array([0]),np.zeros((1,2,3),dtype='i8'),[(0,[[1,0,0],[0,0,0]],None)],1)
    def test_binding(self):
        ix=[1,2];gold=np.array([0,1]);expected=dict(ce=math.log(2.),correct=1,n=2);r=dict(n=2,correct=1,indices=s.commit(ix),marker='m',model='w',arm='k',logits=[[0.,0.],[0.,0.]],predictions=[0,0],cross_entropy=math.log(2.))
        def check(row):return s.endpoint(row,'k',ix,gold,dict(models=dict(k='w')),dict(marker='m'),expected)
        self.assertEqual(check(r)[0].tolist(),[1,0]);
        for bad in [dict(arm='pilot'),dict(marker='x'),dict(model='a'),dict(indices='b'),dict(correct=0),dict(predictions=[True,0]),dict(predictions=[0,1]),dict(logits=[[math.inf,0.],[0.,0.]])]:
            with self.assertRaises(ValueError):check(dict(r,**bad))
