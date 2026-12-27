"""Portable mutation checks. Nothing is fitted; no historical arrays are needed."""
import unittest,copy
from pathlib import Path
import check_results as v

class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.saved=v.inputs()
    def setUp(self):
        self.s,self.f,self.r,self.a=copy.deepcopy(self.saved[:4]);self.h=self.saved[-1];self.x=self.r['full']['all']['ratio'];self.old=self.r['common']['all']['ratio'];self.b=self.r['bootstrap'];self.cell=self.f['records']['0-plain']
    def reject(self,why):
        with self.assertRaisesRegex(ValueError,why):v.checks(self.s,self.f,self.r,self.a,self.h)
    def test_public(self):self.assertEqual(v.run()['audit']['restored_pairs'],2*6047)
    def test_parent_set(self):
        with self.assertRaisesRegex(ValueError,'four parents'):v.run(grouped=Path('unused'))
    def test_altered_threshold(self):self.s['common_threshold']=33;self.reject('design lock')
    def test_reduced_floor(self):self.s['reserve']-=1;self.reject('design lock')
    def test_previous_pilot(self):self.s['old'].append('0');self.reject('design lock')
    def test_graph(self):self.s['shared_components']=1;self.reject('isolation')
    def test_edges(self):self.s['crossing_edges']=1;self.reject('isolation')
    def test_roster(self):self.s['blocks']['3']['added']+=1;self.reject('add-back counts')
    def test_queries(self):self.s['blocks']['3']['queries']+=1;self.reject('invariant roots')
    def test_rootless(self):self.s['blocks']['0']['eligible_in_fit']-=1;self.reject('invariant roots')
    def test_reused_fit(self):self.s['blocks']['1']['fit_hash']=self.s['blocks']['0']['fit_hash'];self.reject('membership inventory')
    def test_ledger(self):del self.f['ledger']['2-plain'];self.reject('freeze inventory')
    def test_missing_solver_receipt(self):del self.f['records']['0-plain'];self.reject('freeze inventory')
    def test_counters(self):self.r['audit']['purged_pairs']+=1;self.reject('accounting')
    def test_wrong_cohort(self):self.cell['block']='1';self.reject('cell identity')
    def test_wrong_earlier(self):self.a['grouped']='none';self.reject('analysis link')
    def test_fit_score(self):self.cell['score']=self.cell['check'];self.reject('paired array inventory')
    def test_solver_gap(self):self.cell['numerics']['max_margin_gap']=1.e-4;self.reject('solver checks')
    def test_bound(self):self.cell['numerics']['min_abs_margin']=0.;self.reject('solver checks')
    def test_vocabulary(self):self.cell['width']+=1;self.reject('feature alignment')
    def test_class_count(self):self.r['balances']['2']['added_positive']+=1;self.reject('restoration balance')
    def test_correct(self):self.x['historical']['correct']-=1;self.reject('metric count')
    def test_ce(self):self.x['grouped']['ce']+=.01;self.reject('loss')
    def test_omitted_block(self):del self.r['full']['0'];self.reject('populations')
    def test_sign(self):self.x['net']+=1;self.reject('paired change')
    def test_switch(self):self.x['fixed']+=1;self.x['lost']+=1;self.reject('switch totals')
    def test_bridge(self):del self.old['residual'];self.reject('three comparisons')
    def test_ratio_only(self):self.r['won_blocks']['ratio']+=1;self.reject('block wins')
    def test_half(self):self.r['half_ratio']=not self.r['half_ratio'];self.reject('half criterion')
    def test_fraction(self):self.r['recovered_fraction']['plain']+=.2;self.reject('recovered fraction')
    def test_seeds(self):self.b['all']['rng']=self.b['common']['rng'];self.reject('group design')
    def test_wrong_cluster_set(self):self.b['all']['components']=4232;self.reject('group design')
    def test_confidence(self):self.b['all']['intervals']['add']['ratio'][1]+=.001;self.reject('exact interval')
    def test_root_counts(self):self.b['all']['roots_sum']-=1;self.reject('shared root denominator')
    def test_order(self):
        sizes,z=v.exact({'5:-2':1,'7:1':38,'5:2':1},40);self.assertEqual(z,[-2/5,1/7]);self.assertEqual(sizes[5],2)
    def test_equal_rates(self):
        h,z=v.exact({'5:1':8,'10:2':2},10);self.assertEqual(z,[.2,.2]);self.assertEqual(h[10],2)
    def test_draw_count(self):
        with self.assertRaisesRegex(ValueError,'sample count'):v.exact({'8:-2':1},2)
    def test_nonbinary(self):
        with self.assertRaisesRegex(ValueError,'draw cell'):v.exact({'7:8':1},1)
