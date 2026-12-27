"""Invented inputs only; no actual fits or protected files."""
from pathlib import Path
import math,unittest
from unittest import mock
import numpy as np
import grouped as op,compare as c,verify_design as d,linear

class Artificial(unittest.TestCase):
    def setUp(self):
        self.rows=[(104,104,105,104),(107,108),(104,105),(108,109),(200,200),(104,200)];self.ix=np.arange(4);self.q=np.array([4,5]);self.y=np.array([0,0,1,1]);self.raw=linear.raw(self.rows)
    def matrices(self):
        vocab,x,b=linear.build(*self.raw,self.ix);_,q,m=linear.build(*self.raw,self.q,vocab);return vocab,x,b,q,m
    def test_presence(self):
        v,x,b,q,m=self.matrices();self.assertEqual(x[0].nnz,5);self.assertEqual(q[0].nnz,0);self.assertEqual(q[1].nnz,1);self.assertEqual(m,4);self.assertEqual(b,0)
    def test_order(self):self.assertNotEqual(linear.ids((104,105)),linear.ids((105,104)))
    def test_repeat(self):self.assertEqual(linear.ids((104,104,104)),linear.ids((104,104)))
    def test_no_padding(self):
        with self.assertRaises(ValueError):linear.ids((101,104))
    def test_empty(self):
        with self.assertRaises(ValueError):linear.ids(())
    def test_no_query_scale(self):
        v,x,_,q,_=self.matrices();proof=op.independent(self.rows,self.ix,self.q,self.y)
        for method in d.VIEWS:
            a,z,t=linear.maps(x,q,self.y,method);self.assertEqual(proof['scale'][method],t);self.assertEqual(z[0].nnz,1);self.assertEqual(z[0,-1],1);self.assertEqual(proof['vocab'],linear.bytes_hash(v))
    def test_no_query_dictionary(self):
        v,x,_,q,_=self.matrices();self.assertNotIn(200,v);self.assertNotIn(105*30522+200,v)
    def test_independent_counts(self):
        t=op.independent(self.rows,self.ix,self.q,self.y);self.assertEqual(t['empty'],1);self.assertEqual(t['unknown'],4)
    def test_no_duplicate_fit(self):
        with self.assertRaises(ValueError):linear.build(*self.raw,np.array([0,1,1]))
    def test_bad_label_set(self):
        with self.assertRaisesRegex(ValueError,'labels'):op.independent(self.rows,self.ix,self.q,np.ones(4,dtype='i8'))
    def test_query_vs_held(self):
        b=np.array([0,1,2,3,4,1,0,0,3]);fit,q=op.indices(b,5,0);self.assertEqual(q.tolist(),[0]);self.assertEqual(fit.tolist(),[1,2,3,4,5,8])
    def test_missing_block(self):
        with self.assertRaisesRegex(ValueError,'ids'):op.indices(np.array([1,2,3,4,4]),5,0)
    def test_threshold(self):self.assertTrue(c.material(-49,4872));self.assertFalse(c.material(-48,4872));self.assertFalse(c.material(49,4872));self.assertTrue(c.material(-1,100))
    def test_ties(self):self.assertEqual(c.summary(np.array([1,0]),np.zeros(2))['correct'],1)
    def test_flip_direction(self):
        rec,diff=c.change(np.array([1,1,0,1]),np.array([2.,-2.,1.,1.]),np.array([-1.,1.,-1.,1.]));self.assertEqual((rec['fixed'],rec['lost'],rec['net']),(1,2,-1));self.assertEqual(diff.tolist(),[1,-1,-1,0])
    def test_stability(self):self.assertEqual(c.summary(np.array([0,1]),np.array([1e3,-1e3]))['ce'],1e3)
    def test_bad_margin(self):
        with self.assertRaisesRegex(ValueError,'panel'):c.summary(np.array([1]),np.array([math.nan]))
    def test_joined_groups(self):
        m=c.cluster_stats(np.array([1,0,1]),np.array([[1,0],[-1,0],[1,-1]]));self.assertEqual(m.tolist(),[[1,-1,0],[2,2,-1]])
    def test_gap_in_order(self):
        with self.assertRaisesRegex(ValueError,'grouping'):c.cluster_stats(np.array([0,2]),np.zeros((2,2),dtype='i8'))
    def test_resample(self):
        x=np.array([[1,1,-1],[3,-2,0],[1,0,1]],dtype='i8');r=c.sample(x,251);rg=np.random.default_rng(d.RNG);self.assertEqual(r.tolist(),[x[rg.integers(3,size=3)].sum(0).tolist() for _ in range(251)])
    def test_root_denominator(self):
        b,h=c.distributions(np.array([[4,-2,1],[5,2,1],[5,2,1]],dtype='i8'));self.assertEqual(b['intervals']['ratio'],[-.5,.4]);self.assertEqual(h['ratio']['5:2'],2)
    def test_bad_delta(self):
        with self.assertRaisesRegex(ValueError,'input'):c.sample(np.array([[1,2,-1]]),3)
    def test_partial_freeze(self):
        with self.assertRaisesRegex(ValueError,'full freeze'):c.confirm(dict(protocol='p',package='z',records={},ledger={}),'p','z')
    def test_partial_parent(self):
        with self.assertRaisesRegex(ValueError,'three inputs'):d.run(membership=Path('not-opened'))
    def test_reserve(self):
        with mock.patch('grouped.shutil.disk_usage',return_value=mock.Mock(free=d.MINIMUM-1)):
            with self.assertRaisesRegex(ValueError,'space'):op.disk(Path('not-opened'))
