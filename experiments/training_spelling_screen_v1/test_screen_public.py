import unittest
import verify_screen as v
class Public(unittest.TestCase):
    def setUp(self):self.r=v.read('aggregate.json');self.p=v.read('prior.json')
    def bad(self):
        with self.assertRaises(ValueError):v.verify(self.r,self.p)
    def test_result(self):self.assertEqual(v.run(),(42,2,4,False))
    def test_wrong_membership(self):self.r['folds'][1]['fit_hash']=self.p['folds'][1]['methods']['matched_block']['fit_hash'];self.bad()
    def test_missing_exclusion(self):self.r['folds'][2]['removed']-=1;self.bad()
    def test_gate_override(self):self.r['consider_transformer']=True;self.bad()
    def test_reference(self):self.p['summary']['purged']['correct']+=1;self.bad()
    def test_partial_solver(self):self.r['checks'].pop();self.bad()
    def test_precision(self):self.r['checks'][2]['max_score_error']=1e-6;self.bad()
    def test_duplicate_solver(self):self.r['checks'][2]=self.r['checks'][1];self.bad()
    def test_slice_counts(self):self.r['slices']['missing']['paired']['lost']+=1;self.bad()
    def test_suppression(self):self.r['slices']['missing']['n']=23;self.bad()
    def test_bad_loss(self):self.r['summary']['real']['sse']=float('nan');self.bad()
    def test_rotation(self):self.r['mapping']['rotation_digest']='other';self.bad()
