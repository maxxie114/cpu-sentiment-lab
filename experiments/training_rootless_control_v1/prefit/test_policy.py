"""Artificial graph, fitting interfaces and paired arithmetic; no real data or fitting."""
from pathlib import Path
import unittest
from unittest import mock
import numpy as np
import restore_rows as rr,contrast as c,check_plan as cfg,compare as pc,grouped as g

class Graph(unittest.TestCase):
    def setUp(self):
        self.parts=[[0,5,6],[1,7],[2],[3],[4],[8,9],[10],[11],[12,13],[14]];self.edges={(5,0),(6,5),(7,1),(8,9),(12,13)};self.lanes=[0,1,2,3,4,0,0,1,0,0,1,2,3,3,4]
    def setup_graph(self):return rr.derive(self.parts,self.edges,self.lanes,5)
    def test_rootless(self):
        pool,parts,labels=self.setup_graph();self.assertEqual(pool,set(range(8,15)));self.assertEqual(labels.tolist(),list(range(5)))
    def test_no_indirect_contact(self):
        pool,b,_=self.setup_graph();_,q,fresh,add=rr.restore(self.lanes,5,0,pool,b,self.edges);self.assertEqual(q.tolist(),[0]);self.assertEqual(add,[8,9]);self.assertNotIn(6,fresh);self.assertIn(7,fresh)
    def test_exact_coverage(self):
        pool,b,_=self.setup_graph();counts=[]
        for k in range(5):
            _,q,fresh,add=rr.restore(self.lanes,5,k,pool,b,self.edges);counts.extend(add);self.assertTrue(pool.issubset(fresh));self.assertTrue(set(q).isdisjoint(fresh))
        self.assertEqual(sorted(counts),sorted(pool))
    def test_mixed_block(self):
        self.lanes[6]=1
        with self.assertRaisesRegex(ValueError,'mixed'):self.setup_graph()
    def test_broken_path(self):
        self.edges.remove((6,5))
        with self.assertRaisesRegex(ValueError,'reachability'):self.setup_graph()
    def test_crossing_edge(self):
        self.edges.add((0,7))
        with self.assertRaisesRegex(ValueError,'crossing'):self.setup_graph()
    def test_bad_roster(self):
        self.parts[-1]=[13]
        with self.assertRaisesRegex(ValueError,'vertices'):self.setup_graph()
    def test_false_rootless(self):
        pool,b,_=self.setup_graph()
        with self.assertRaisesRegex(ValueError,'complement'):rr.restore(self.lanes,5,0,pool|{6},b,self.edges)
    def test_shuffled_groups(self):
        p,b,y=self.setup_graph();self.parts.reverse();self.parts=[g[::-1] for g in self.parts];z,m,v=self.setup_graph();self.assertEqual((p,b),(z,m));self.assertTrue(np.array_equal(y,v))
    def test_two_roots_same_group(self):
        p,b,y=rr.derive([[0,2],[1],[3]],{(0,2)},[1,0,1,2],3);self.assertEqual(y.tolist(),[0,1,0]);self.assertEqual(p,{3})
    def test_no_extra_for_lane(self):
        self.lanes[-1]=0;pool,b,_=self.setup_graph();a,q,fresh,add=rr.restore(self.lanes,5,4,pool,b,self.edges);self.assertEqual(add,[]);self.assertTrue(np.array_equal(a,fresh))
    def test_previous_sources(self):
        for n,h in cfg.PREVIOUS.items():self.assertEqual(cfg.sha(cfg.HERE/n),h)
    def test_partial_reference(self):
        with self.assertRaisesRegex(ValueError,'four parents'):cfg.references(grouped=Path('unused'))
    def test_storage(self):
        with mock.patch('grouped.shutil.disk_usage',return_value=mock.Mock(free=1039999999)):
            with self.assertRaisesRegex(ValueError,'space'):g.disk(Path('not-created'))

class Paired(unittest.TestCase):
    def make(self):
        y=np.array([1,0,1,0]);base=np.array([-1.,2.,1.,-1.]);new=np.array([1.,2.,1.,-1.]);old=np.array([1.,-1.,1.,-1.]);return pc.change(y,new,base)[0],pc.change(y,new,old)[0],pc.change(y,base,old)[0]
    def test_telescope(self):self.assertEqual(c.check_bridge(*self.make(),2),.5)
    def test_wrong_net(self):
        a,b,d=self.make();b['net']=0
        with self.assertRaisesRegex(ValueError,'telescope'):c.check_bridge(a,b,d,2)
    def test_sign(self):
        a,b,d=self.make();a['loss_delta']*=-1
        with self.assertRaisesRegex(ValueError,'telescope'):c.check_bridge(a,b,d,2)
    def test_bad_join(self):
        a,b,d=self.make();a['grouped']['correct']=0
        with self.assertRaisesRegex(ValueError,'pairing'):c.check_bridge(a,b,d,2)
    def test_no_double_vote(self):
        groups=np.array([0,1,1,0]);d=np.array([[1,-1],[1,1],[1,-1],[1,1]]);b,h=c.draws(groups,{'a':d},71,99);self.assertEqual(b['intervals']['a']['ratio'],[1.,1.]);self.assertEqual(h['a']['ratio'],{'4:4':99})
    def test_joint(self):
        groups=np.array([0,0,1,2]);d=np.array([[1,0],[0,1],[-1,1],[1,-1]]);b,h=c.draws(groups,dict(add=d,residual=-d),73,150)
        self.assertEqual(b['rng'],73);self.assertEqual(h['add']['plain'],{str(k.split(':')[0])+':'+str(-int(k.split(':')[1])):v for k,v in h['residual']['plain'].items()})
    def test_different_sizes(self):
        g=np.array([0,0,0,1,2]);a=np.ones((5,2),dtype='i8');b,h=c.draws(g,{'a':a},42,200);self.assertLess(b['roots_min'],b['roots_max']);self.assertEqual(b['intervals']['a']['plain'],[1.,1.])
    def test_half_cut(self):self.assertTrue(2*34>=cfg.DEFICIT['ratio']>2*33)
    def test_freeze_guard(self):
        with self.assertRaisesRegex(ValueError,'full freeze'):pc.confirm(dict(protocol='p',package='z',records={},ledger={}),'p','z')
    def test_strict_threshold(self):self.assertEqual(pc.summary(np.array([0,1]),np.array([0.,0.]))['correct'],1)
    def test_invalid_join(self):
        with self.assertRaisesRegex(ValueError,'binary panel'):pc.summary(np.array([0]),np.array([float('nan')]))
