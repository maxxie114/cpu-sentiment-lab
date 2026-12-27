"""Public only: exercises sample-weighting, edge cases and record mutations."""
import unittest,copy
from pathlib import Path
import verify_clusters as v

class Bootstrap(unittest.TestCase):
    def test_quantile_ranks(self):
        # For 40 draws, percentile ranks one and 39 are chosen, not interpolated.
        d,z=v.order_stats({'4:-1':1,'8:1':37,'10:2':1,'40:9':1},40)
        self.assertEqual(z,dict(nonpositive=1,interval=[-.25,.2]));self.assertEqual(d[4],37)
    def test_weighting(self):
        d,z=v.order_stats({'12:1':2,'4:1':1,'10:2':1},4)
        self.assertEqual(z['interval'],[1/12,1/4]);self.assertEqual(d,{6:2,2:1,5:1})
    def test_signed_tie(self):
        _,z=v.order_stats({'2:-1':1,'4:0':2,'6:1':7},10);self.assertEqual(z['nonpositive'],3)
    def test_odd_denom(self):
        with self.assertRaisesRegex(ValueError,'resample cell'):v.order_stats({'3:2':1},1)
    def test_invalid_net(self):
        with self.assertRaisesRegex(ValueError,'resample cell'):v.order_stats({'4:5':1},1)
    def test_count_mismatch(self):
        with self.assertRaisesRegex(ValueError,'resample count'):v.order_stats({'6:3':2},3)
    def test_impossible_omission(self):
        self.assertFalse(v.possible(.18,101,[1,2,368]));self.assertTrue(v.possible(98/9008,101,[368]))

class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=v.load(v.ROOT/'results.json',v.RESULT);cls.hist=v.load(v.ROOT/'frequencies.json',cls.panel['distribution'])
    def setUp(self):
        self.p=v.load(v.ROOT/'membership.json',v.SEAL);self.r=copy.deepcopy(self.panel);self.o=self.r['outputs'];self.b=self.r['bootstrap'];self.l=self.r['leave_out']['uniform']
    def test_all(self):
        p,r=v.run();self.assertEqual(r['audit']['checked_deletions'],4232)
    def test_single_parent(self):
        with self.assertRaisesRegex(ValueError,'both parents'):v.run(students=Path('.'))
    def test_scope(self):
        self.r['new_predictions']=1
        with self.assertRaisesRegex(ValueError,'scope'):v.validate(self.p,self.r,self.hist)
    def test_census_pin(self):
        self.p['block_commitment']='bad'
        with self.assertRaisesRegex(ValueError,'commitments'):v.membership(self.p)
    def test_duplicate_max(self):
        self.p['root_histogram']['368']=2
        with self.assertRaisesRegex(ValueError,'largest'):v.membership(self.p)
    def test_count_groups(self):
        self.p['root_histogram']['1']+=1
        with self.assertRaisesRegex(ValueError,'group counts'):v.membership(self.p)
    def test_missing_start(self):
        del self.o['remaining']['methods']['rotated']['starts']['601']
        with self.assertRaisesRegex(ValueError,'start values'):v.recombine(self.o)
    def test_omitted_roots(self):
        self.o['remaining']['roots']+=1
        with self.assertRaisesRegex(ValueError,'panel structure'):v.recombine(self.o)
    def test_wrong_denominator(self):
        self.o['remaining']['changes']['uniform']['delta']=98/9744
        with self.assertRaisesRegex(ValueError,'paired totals'):v.recombine(self.o)
    def test_loss_floor(self):
        self.o['largest']['methods']['aligned']['starts']['607']['ce']=0.
        with self.assertRaisesRegex(ValueError,'start values'):v.recombine(self.o)
    def test_unpaired_seed(self):
        self.o['largest']['changes']['uniform']['starts']['601']['lost']+=1
        with self.assertRaisesRegex(ValueError,'seed change'):v.recombine(self.o)
    def test_group_recombination(self):
        z=self.o['largest']['changes']['uniform'];z['fixed']+=1;z['lost']+=1;z['starts']['601']['fixed']+=1;z['starts']['601']['lost']+=1
        with self.assertRaisesRegex(ValueError,'switch recombination'):v.recombine(self.o)
    def test_range_limits(self):
        self.l['minimum']=.014
        with self.assertRaisesRegex(ValueError,'omission range'):v.deletion_checks(self.r,self.p)
    def test_omission_count(self):
        self.l['positive']-=1
        with self.assertRaisesRegex(ValueError,'number of exclusions'):v.deletion_checks(self.r,self.p)
    def test_point_criterion(self):
        self.l['reaching_one_pp']-=1
        with self.assertRaisesRegex(ValueError,'signs and threshold'):v.deletion_checks(self.r,self.p)
    def test_copies(self):
        self.b['once']+=1
        with self.assertRaisesRegex(ValueError,'multiplicity'):v.boot_checks(self.b,self.hist)
    def test_rng(self):
        self.b['rng']+=1
        with self.assertRaisesRegex(ValueError,'design'):v.boot_checks(self.b,self.hist)
    def test_bad_denominator_count(self):
        self.b['root_sum']+=1
        with self.assertRaisesRegex(ValueError,'denominator summary'):v.boot_checks(self.b,self.hist)
    def test_false_quantile(self):
        self.b['controls']['rotated']['interval'][1]+=.001
        with self.assertRaisesRegex(ValueError,'quantiles'):v.boot_checks(self.b,self.hist)
    def test_wrong_sign(self):
        self.b['controls']['uniform']['nonpositive']=0
        with self.assertRaisesRegex(ValueError,'quantiles'):v.boot_checks(self.b,self.hist)
    def test_audit_size(self):
        self.r['audit']['decisions']-=1
        with self.assertRaisesRegex(ValueError,'accounting'):v.validate(self.p,self.r,self.hist)
