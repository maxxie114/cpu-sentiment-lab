import unittest
import verify_span as v
class Verify(unittest.TestCase):
    def setUp(self):self.q=v.read(v.ROOT/'aggregate.json');self.p=v.read(v.ROOT/'prior-readout.json');self.z=self.q['folds'][0]
    def run_check(self):v.verify(self.q,self.p)
    def test_history(self):self.run_check()
    def test_coverage(self):
        self.q['coverage']+=1
        with self.assertRaises(ValueError):self.run_check()
    def test_fold_size(self):
        self.z['methods']['placebo']['n_fit']-=1
        with self.assertRaises(ValueError):self.run_check()
    def test_direction(self):
        self.z['paired']['placebo_minus_matched_block']['fixed']-=1
        with self.assertRaises(ValueError):self.run_check()
    def test_pooled_rate(self):
        self.q['summary']['all']['agreement']+=.1
        with self.assertRaises(ValueError):self.run_check()
    def test_duplicate_fit(self):
        self.z['methods']['placebo']['fit_hash']=self.z['methods']['matched_block']['fit_hash']
        with self.assertRaises(ValueError):self.run_check()
    def test_distinct_fits(self):
        self.q['solver_count']+=1
        with self.assertRaises(ValueError):self.run_check()
    def test_precision(self):
        self.z['methods']['all']['max_score_error']=.01
        with self.assertRaises(ValueError):self.run_check()
