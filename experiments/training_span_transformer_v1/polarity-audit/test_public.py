import unittest
import verify_polarity as v
class Public(unittest.TestCase):
    def setUp(self):self.q=v.read('aggregate.json');self.r=v.read('prior/report.json');self.p=v.read('prior/strata.json');self.a=v.read('prior/audit.json')
    def check(self):v.verify(self.q,self.r,self.p,self.a)
    def reject(self):
        with self.assertRaises(ValueError):self.check()
    def test_all_pins(self):self.assertEqual(v.run()['checks']['roots'],6047)
    def test_decision_count(self):self.q['checks']['decisions']+=2;self.reject()
    def test_original_test(self):self.r['original_test_opened']=True;self.reject()
    def test_class_reversed(self):
        z=self.q['tie_resolved'];z['same'],z['opposite']=z['opposite'],z['same'];self.reject()
    def test_floats(self):self.q['none']['seeds']['601']['lost']=3.0;self.reject()
    def test_impossible_pairs(self):
        z=self.q['none']['seeds']['601'];z['lost']+=250;z['fixed']+=250;self.reject()
    def test_bad_score(self):self.q['all_roots']['seeds']['607']['retained_score']=float('nan');self.reject()
    def test_direct_scores(self):self.q['phrase_reference']['seeds']['607']['blocked_score']+=.1;self.reject()
    def test_suppression(self):self.q['strict']['groups']['same']['roots']=1;self.reject()
    def test_disclosed_tiny_band(self):self.q['by_coverage']['at_least_90']['opposite']['roots']=29;self.reject()
    def test_external_history(self):self.p['bands']['half_to_90']['results']['607']['retained']-=1;self.reject()
    def test_old_seeds(self):self.r['by_seed'][1]['lost']+=1;self.reject()
    def test_unequal_weights(self):self.q['standardized']['weights']['below_half']+=1;self.reject()
    def test_common_effect(self):self.q['standardized']['effects']['same']['effect']+=.0001;self.reject()
    def test_involution(self):
        t=self.q['tie_resolved']['opposite'];v.equal(v.complement(v.complement(t)),t,'involution');self.assertAlmostEqual(v.delta(t)[1],-v.delta(v.complement(t))[1])
