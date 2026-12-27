"""Mutation and numerical checks on aggregate data only."""
import unittest,copy
from pathlib import Path
import verify_results as v

class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.original=v.inputs()
    def setUp(self):
        self.s,self.f,self.r,self.start=copy.deepcopy(self.original[:4]);self.h=self.original[4];self.p=self.r['paired'];self.t=self.p['all']['ratio'];self.b=self.r['bootstrap'];self.cell=self.f['records']['0-ratio']
    def reject(self,why):
        with self.assertRaisesRegex(ValueError,why):v.checks(self.s,self.f,self.r,self.start,self.h)
    def test_clean(self):self.assertTrue(v.run()['material_drop'])
    def test_partial(self):
        with self.assertRaisesRegex(ValueError,'parents together'):v.run(lexical=Path('not-used'))
    def test_deviation(self):self.s['material_net_at_most']=-50;self.reject('design constants')
    def test_pilot(self):self.s['old'].append('0');self.reject('design constants')
    def test_spare(self):self.s['reserve']-=1;self.reject('design constants')
    def test_duplicate_fit(self):self.s['split']['blocks']['0']['fit_hash']=self.s['split']['blocks']['1']['fit_hash'];self.reject('distinct sets')
    def test_crossing(self):self.s['split']['crossing_edges']=1;self.reject('partition')
    def test_missing(self):del self.f['records']['4-plain'];self.reject('freeze inventory')
    def test_ledger(self):del self.f['ledger']['1-plain'];self.reject('freeze inventory')
    def test_reassigned(self):self.cell['block']='2';self.reject('frozen block')
    def test_stationarity(self):self.cell['numerics']['newton']['gradient']=1e-4;self.reject('solver checks')
    def test_sign_bound(self):self.cell['numerics']['min_abs_margin']=0.;self.reject('solver checks')
    def test_solver_gap(self):self.cell['numerics']['max_margin_gap']=1e-4;self.reject('solver checks')
    def test_duplicate(self):self.cell['check']=self.cell['score'];self.reject('distinct margin arrays')
    def test_features(self):self.cell['width']+=1;self.reject('matched features')
    def test_freeze(self):self.start['freeze']='x';self.reject('comparison marker')
    def test_tallies(self):self.r['audit']['checked_scales']-=1;self.reject('audit population')
    def test_balance(self):self.r['blocks']['4']['fit_positive']+=1;self.reject('fit prevalence')
    def test_accuracy(self):self.t['historical']['accuracy']+=.1;self.reject('accuracy')
    def test_ce(self):self.t['grouped']['ce']-=.001;self.reject('loss')
    def test_delta_sign(self):self.t['delta']*=-1;self.reject('paired change')
    def test_retained_totals(self):self.t['lost']+=1;self.t['fixed']+=1;self.reject('paired sums')
    def test_net_criterion(self):self.r['material_drop']=False;self.reject('planning criterion')
    def test_unknown_block(self):del self.p['1'];self.reject('block inventory')
    def test_intersection(self):self.r['intersections']['1']['0']-=1;self.reject('intersection counts')
    def test_swapped(self):self.r['intersections']['1']['0']-=1;self.r['intersections']['1']['2']+=1;self.reject('intersection totals')
    def test_unweighted(self):self.b['roots_sum']+=1;self.reject('root denominators')
    def test_interval(self):self.b['intervals']['ratio'][0]*=-1;self.reject('exact component limits')
    def test_seed(self):self.b['rng']+=1;self.reject('sampling design')
    def test_bad_hist(self):
        with self.assertRaisesRegex(ValueError,'empirical cells'):v.exact({'2:3':1},1)
    def test_wrong_count(self):
        with self.assertRaisesRegex(ValueError,'draw count'):v.exact({'2:1':1},2)
    def test_odd_size(self):
        den,ends=v.exact({'5:-1':1,'7:2':38,'6:2':1},40);self.assertEqual(ends,[-.2,2/7]);self.assertEqual(den[7],38)
    def test_ratio_equality(self):
        den,ends=v.exact({'8:2':6,'4:1':3},9);self.assertEqual(ends,[.25,.25])
