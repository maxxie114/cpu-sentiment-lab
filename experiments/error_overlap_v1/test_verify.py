import unittest
import verify_overlap as v
class Metadata(unittest.TestCase):
    def setUp(self):self.q=v.read(v.BASE/'results.json');self.r=self.q['results']
    def test_arithmetic(self):self.assertEqual(v.verify(self.q)['n'],872)
    def test_marginal(self):
        self.r['wrong']['503-aligned']+=2
        with self.assertRaises(ValueError):v.verify(self.q)
    def test_overlap(self):
        self.r['pairs']['within_seed']['both_wrong']-=1
        with self.assertRaises(ValueError):v.verify(self.q)
    def test_persistent(self):
        self.r['persistent_any_unanimous']=119
        with self.assertRaises(ValueError):v.verify(self.q)
    def test_new_label(self):
        self.q['reused']=False
        with self.assertRaises(ValueError):v.verify(self.q)
    def test_bad_triad(self):
        self.r['replay_triple']=[613,91,59,109]
        with self.assertRaises(ValueError):v.verify(self.q)
    def test_overcount(self):
        self.r['grid'][0][0]+=1
        with self.assertRaises(ValueError):v.verify(self.q)
    def test_lost_recipe(self):
        del self.r['recipe_recovery']['aligned']
        with self.assertRaises(ValueError):v.verify(self.q)
