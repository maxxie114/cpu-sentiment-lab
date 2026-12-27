import unittest,itertools,math
import geometry as g
import distance_check as a
import verify_geometry as v

class Direct(unittest.TestCase):
    def test_directions(self):
        x=[[3,1,1,0],[3,1,-1,0],[1,-1,1,0],[1,-1,-1,0]]
        gram=[[sum(z*w for z,w in zip(u,i)) for u in x] for i in x];r=g.report(gram,4)
        self.assertEqual(r['energy'],7.);self.assertEqual(r['norm']['G'],2.);self.assertAlmostEqual(r['norm']['S'],2**.5);self.assertEqual(r['norm']['A'],1.);self.assertEqual(r['norm']['X'],0.)
        self.assertEqual(r['retained'],1.);self.assertTrue(g.gate(r)['eligible'])
    def test_distance_polarization(self):
        x=[0,3,-4,2,5];d=[[(u-v)**2 for u in x] for v in x];self.assertEqual(a.recover(d),[[u*v for u in x[1:]] for v in x[1:]])
    def test_scalar_parallel_fails(self):
        x=(4.,2.,4.,2.);r=g.report([[i*j for i in x] for j in x],1);self.assertFalse(g.gate(r)['eligible']);self.assertEqual(r['retained'],0.)
    def test_zero(self):
        q=g.report([[0.]*4 for _ in range(4)],2);self.assertFalse(g.gate(q)['eligible']);self.assertIsNone(q['differential_cos'])
    def test_rule_boundaries(self):
        vals=dict(differential_cos=.5,fractions=dict(G=.25),retained=.75);self.assertTrue(g.gate(vals)['eligible']);vals['differential_cos']=.499999;self.assertFalse(g.gate(vals)['eligible'])
    def test_norm_group(self):
        for k in ['layers.2.norm2.weight','norm.bias','classifier.0.weight']:self.assertEqual(g.group(k),'norms')
        self.assertEqual(g.group('layers.1.self_attn.in_proj_weight'),'block2');self.assertEqual(g.group('classifier.4.bias'),'classifier')
        with self.assertRaises(ValueError):g.group('tokens.weight')
    def test_nonfinite(self):
        with self.assertRaises(ValueError):g.report([[math.nan]*4 for _ in range(4)],1)

class Evidence(unittest.TestCase):
    def setUp(self):self.r=g.read(v.BASE/'geometry.json');self.q=g.read(v.BASE/'distances.json')
    def test_public(self):self.assertTrue(v.verify(self.r,self.q)['eligible'])
    def test_gate_substitute(self):
        self.r['terminal_rule']['eligible']=False
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_counts(self):
        self.r['geometry']['71']['norms']['parameters']+=1
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_changed_distance(self):
        self.q['distances_squared']['213']['positions'][3]+=.01
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_omitted(self):
        del self.r['geometry']['142']
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_mixed_order(self):
        self.r['arm_order'].reverse()
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_changed_gram(self):
        self.r['geometry']['284']['all']['gram'][3][2]=-.02
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
