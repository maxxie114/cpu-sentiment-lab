import unittest,math
import numpy as np
import screen as s

class Matrices(unittest.TestCase):
    def setUp(self):
        self.w=['']*104+['alpha','bravo','zebra','b','##alpha','#####'];self.b,self.perm,self.g,self.single=s.mapping(self.w)
    def test_drift(self):
        s.check_map(self.w,self.b,self.perm,self.g,self.single);self.perm[104]=107
        with self.assertRaises(ValueError):s.check_map(self.w,self.b,self.perm,self.g,self.single)
    def test_energy(self):
        m=s.features(self.w,self.b,self.perm);self.assertEqual(m[107,107],1.);self.assertAlmostEqual(m[104,104],2**-.5);self.assertAlmostEqual(float(m.getrow(104).power(2).sum()),1.)
    def test_initial_and_continuation_share(self):
        m=s.features(self.w,self.b,range(len(self.w)));self.assertAlmostEqual(float(m.getrow(104).multiply(m.getrow(108)).sum()),.5);self.assertEqual(m[104,108],0.)
    def test_tie_and_direction(self):
        v=s.info(dict(real=np.array([0.,1.,1.]),rotated=np.array([1.,-1.,0.])),np.array([0,1,0]));self.assertEqual(v['paired'],{'fixed':2,'lost':1});self.assertAlmostEqual(v['real']['sse'],5.)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):s.info(dict(real=np.array([float('inf')]),rotated=np.ones(1)),np.ones(1))
    def test_all_exposures(self):
        roots=[(105,106,107,108,109),(103,112,119,107)];phrases=[(105,106,107,108),(106,107,108,109),(105,106,107)];h=s.hashlib.sha256(s.p.code([1,4])).hexdigest();old={'fold':0,'n_query':1,'n_exposed':2,'methods':{'purged':{'n_fit':2,'fit_hash':h}}};ids,hold,d=s.membership(roots,np.array([0,1]),phrases,0,old);self.assertEqual(ids.tolist(),[1,4]);old['n_exposed']=1
        with self.assertRaises(ValueError):s.membership(roots,np.array([0,1]),phrases,0,old)
