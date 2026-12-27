import unittest
import verify_readout as v
class Verify(unittest.TestCase):
    def setUp(self):self.r=v.read(v.BASE/'aggregate.json');self.q=v.read(v.BASE/'second.json')
    def test_verified(self):v.verify(self.r,self.q)
    def test_changed_count(self):
        self.r['views']['leading']['folds'][1]['correct']+=1
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_direction(self):
        self.r['difference']*=-1
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_changed_repeat(self):
        self.q['checks']['full']['by_fold'][0]-=1
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_missing_view(self):
        del self.r['views']['permuted']
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
    def test_projection_precision(self):
        self.q['variance_retained']+=.01
        with self.assertRaises(ValueError):v.verify(self.r,self.q)
