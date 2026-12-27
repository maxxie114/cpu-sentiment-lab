"""Synthetic distribution checks plus mutations of aggregate, non-row evidence."""
import unittest,itertools,math,json,copy
from pathlib import Path
import aggregates as g
import verify_pairs as v
from anchors import ROOT,load,enc,h

class ExactLaws(unittest.TestCase):
    def enumerate(self,hist):
        z=[p.count('+')-p.count('-') for p,t in hist.items() for _ in range(t)];return [sum(v) for v in itertools.product(z,repeat=len(z))]
    def bounds(self,s):
        s=sorted(s);return [s[math.ceil(q*len(s))-1] for q in (.025,.975)]
    def test_independent(self):
        for group in [{'++':1,'-0':1,'00':1},{'-+':1,'+-':2},{'++':1,'--':1,'0+':1,'-0':1}]:self.assertEqual(g.net_limits(g.step_pmf([group])),self.bounds(self.enumerate(group)))
    def test_between(self):
        a={'-+':1,'0-':1,'++':1};b={'--':1,'0+':1,'+0':1};s=[x-y for x in self.enumerate(a) for y in self.enumerate(b)]
        self.assertEqual(g.net_limits(g.difference(g.step_pmf([a]),g.step_pmf([b]))),self.bounds(s))
    def test_preserve_groups(self):
        self.assertEqual(g.net_limits(g.step_pmf([{'++':2},{'--':3}])),[-2,-2])
    def test_cancellation(self):self.assertEqual(g.net_limits(g.step_pmf([{'+-':11,'-+':403}])),[0,0])
    def test_bad_mass(self):
        with self.assertRaisesRegex(ValueError,'mass'):g.net_limits((0,[.3,.1]))

class Public(unittest.TestCase):
    def setUp(self):
        self.c=load(ROOT/'membership.json',g.SEAL);self.r=load(ROOT/'outcomes.json',v.OUT);self.profile=self.c['folds']['1']['groups'];self.z=self.r['folds'];self.one=self.z['1']['full']['higher']
    def counts(self):g.verify_cells(self.c,self.z)
    def test_both(self):
        z=v.run();self.assertEqual(sum(z['full'][s]['changes']['uniform']['net'] for s in g.HALVES),101);self.assertEqual(sum(z['full'][s]['changes']['rotated']['net'] for s in g.HALVES),139)
    def test_plan_commitment(self):self.assertEqual(h(ROOT/'PLAN.md'),g.PLAN)
    def test_incomplete_external(self):
        with self.assertRaisesRegex(ValueError,'all three'):v.run(students=ROOT)
    def test_anon(self):
        self.r['new_predictions']=1
        with self.assertRaisesRegex(ValueError,'scope'):g.verify(self.c,self.r)
    def test_other_split(self):
        self.z['0']=self.z['1']
        with self.assertRaisesRegex(ValueError,'fold coverage'):self.counts()
    def test_half_size(self):
        self.profile['full']['higher']['n']-=1
        with self.assertRaisesRegex(ValueError,'half split'):g.memberships(self.c)
    def test_wrong_boundary(self):
        self.c['folds']['2']['tie']['last_higher']='1/100'
        with self.assertRaisesRegex(ValueError,'ties'):g.memberships(self.c)
    def test_preserve_unigrams(self):
        self.profile['balanced']['higher']['unseen_unigram_positions']=2
        with self.assertRaisesRegex(ValueError,'matched cohort'):g.memberships(self.c)
    def test_equal_length(self):
        self.profile['balanced']['lower']['length_profile']='f'*64
        with self.assertRaisesRegex(ValueError,'length matching'):g.memberships(self.c)
    def test_wrong_fraction(self):
        self.profile['full']['lower']['mean_absent']=.9
        with self.assertRaisesRegex(ValueError,'novelty direction'):g.memberships(self.c)
    def test_extra_positions(self):
        self.profile['full']['higher']['pair_positions']+=1
        with self.assertRaisesRegex(ValueError,'pair inventory'):g.memberships(self.c)
    def test_missing_row(self):
        self.one['roots']-=1
        with self.assertRaisesRegex(ValueError,'cell structure'):self.counts()
    def test_invalid_joint(self):
        self.one['patterns']['uniform']['00']-=1
        with self.assertRaisesRegex(ValueError,'paired patterns'):self.counts()
    def test_bad_sign(self):
        self.one['patterns']['uniform']['XX']=self.one['patterns']['uniform'].pop('00')
        with self.assertRaisesRegex(ValueError,'paired patterns'):self.counts()
    def test_wrong_count(self):
        self.one['methods']['aligned']['601']['correct']+=1
        with self.assertRaisesRegex(ValueError,'repairs'):self.counts()
    def test_loss_bound(self):
        self.one['methods']['uniform']['601']['cost']=0.
        with self.assertRaisesRegex(ValueError,'loss'):self.counts()
    def test_inclusion(self):
        self.z['1']['balanced']['higher']['methods']['aligned']['601']['cost']=1e4
        with self.assertRaisesRegex(ValueError,'inclusion'):self.counts()
    def test_change_bounds(self):
        self.r['bounds']['uniform']['interaction'][0]+=1
        with self.assertRaisesRegex(ValueError,'quantiles'):g.verify(self.c,self.r)
    def test_counts_ledger(self):
        self.r['audit']['decisions']=9744
        with self.assertRaisesRegex(ValueError,'audit size'):g.verify(self.c,self.r)
    def test_equal_denominators(self):
        s=g.summarize(self.c,self.z,self.r['bounds']);d=s['full']['interaction']['uniform'];a,b=[s['full'][k]['changes']['uniform']['delta'] for k in g.HALVES];self.assertAlmostEqual(d['delta'],a-b);self.assertAlmostEqual(d['delta'],d['net']/4872)
