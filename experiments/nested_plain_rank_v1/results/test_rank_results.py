"""Portable evidence regression tests; no Python ML packages or private files."""
import itertools,unittest,math
import verify_rank_results as v

class TestRecords(unittest.TestCase):
    def setUp(self):
        self.s=v.read(v.ROOT/'protocol.json')
        self.t,self.x,self.fr,self.m,self.rc,self.q,self.a=[v.read(v.E/(k+'.json')) for k in ('assignment','execution','freeze','marker','receipt','report','audit')]
        self.z=self.t['summary'];self.u=self.x['arms']['1-601-plain_rank'];self.lines=(v.E/'training.log').read_text().splitlines()
    def target(self):v.assignment(self.s,self.t,(v.E/'targets.log').read_text().splitlines())
    def training(self):
        self.fr['execution']=v.sha(self.x);v.training(self.s,self.t,self.x,self.fr,self.lines)
    def links(self):v.linked(self.s,self.fr,self.m,self.rc,self.q,self.a)
    def results(self):v.outcomes(self.s,self.q,self.a)
    def test_all(self):self.assertEqual(v.run()[0]['steps'],2368)
    def test_fold(self):
        self.s['fold']=0
        with self.assertRaisesRegex(ValueError,'cohort'):v.validate(self.s)
    def test_smaller_threshold(self):
        self.s['relative_floor']=.09
        with self.assertRaisesRegex(ValueError,'gate'):v.validate(self.s)
    def test_sparse_target(self):
        self.z['solutions']['newton']['changed']=14179
        with self.assertRaisesRegex(ValueError,'displacement'):self.target()
    def test_alternate_shift(self):
        self.z['solutions']['alternate']['mean_abs_change']=0.
        with self.assertRaisesRegex(ValueError,'displacement'):self.target()
    def test_bound(self):
        self.t['parts'][2]['numerics']['min_abs_margin']=0.
        with self.assertRaisesRegex(ValueError,'solver'):self.target()
    def test_no_ratio_scale(self):
        self.t['parts'][0]['scale']='f'*64
        with self.assertRaisesRegex(ValueError,'unit'):self.target()
    def test_inner_holdout(self):
        self.t['parts'][1]['fit']-=1
        with self.assertRaisesRegex(ValueError,'membership'):self.target()
    def test_singletons(self):
        self.z['solutions']['newton']['singletons']+=1
        with self.assertRaisesRegex(ValueError,'cell'):self.target()
    def test_stability(self):
        self.z['solutions']['alternate']['probability_hash']='0'*64
        with self.assertRaisesRegex(ValueError,'stability'):self.target()
    def test_two_states(self):
        self.fr['models']['1-601-plain_rank']=self.fr['models']['1-607-plain_rank']
        with self.assertRaisesRegex(ValueError,'two states'):self.training()
    def test_ledger(self):
        self.u['ledger']['0001.open']['prior']+=.01
        with self.assertRaisesRegex(ValueError,'ledger'):self.training()
    def test_storage(self):
        self.lines[1]='next 1-601-plain_rank 1072499999 1072500000'
        with self.assertRaisesRegex(ValueError,'storage'):self.training()
    def test_midpoint(self):
        self.u['midpoint']['step']+=1
        with self.assertRaisesRegex(ValueError,'stream'):self.training()
    def test_payload(self):
        self.u['terminal']['payload']='0'*64
        with self.assertRaisesRegex(ValueError,'terminal'):self.training()
    def test_no_resume(self):
        self.u['terminal']['previous']='0'*64;self.u['done']['history']=v.sha(self.u['terminal'])
        with self.assertRaisesRegex(ValueError,'state'):self.training()
    def test_control(self):
        del self.m['prior_caches']['1-607-aligned']
        with self.assertRaisesRegex(ValueError,'old caches'):self.links()
    def test_selection(self):
        self.q['selection']=True
        with self.assertRaisesRegex(ValueError,'scope'):self.links()
    def test_no_test(self):
        self.fr['original_test_opened']=True
        with self.assertRaisesRegex(ValueError,'scope'):self.links()
    def test_no_pilot(self):
        self.q['models']['0-601-aligned']=self.q['models']['1-601-aligned']
        with self.assertRaisesRegex(ValueError,'methods'):self.results()
    def test_recount(self):
        self.a['new_decisions']=9952
        with self.assertRaisesRegex(ValueError,'counts'):self.results()
    def test_swapped_signs(self):
        self.q['contrasts']['aligned']['difference']*=-1
        with self.assertRaisesRegex(ValueError,'net'):self.results()
    def test_per_start(self):
        self.q['contrasts']['aligned']['seeds']['607']['lost']+=1
        with self.assertRaisesRegex(ValueError,'switches'):self.results()
    def test_logloss(self):
        self.q['models']['1-601-plain_rank']['ce']+=.01
        with self.assertRaisesRegex(ValueError,'pooled'):self.results()
    def test_joint(self):
        self.a['patterns']['rotated']['00']-=1
        with self.assertRaisesRegex(ValueError,'sign counts'):self.results()
    def test_quantile_guard(self):
        self.q['contrasts']['aligned']['interval'][1]+=.001
        with self.assertRaisesRegex(ValueError,'paired quantiles'):self.results()
    def test_exhaustive(self):
        for hist in [{'++':1,'0-':1,'--':1,'00':1},{'00':2},{'-+':2,'0+':1},{'+-':1,'0+':1,'--':1}]:
            d=[k.count('+')-k.count('-') for k,num in hist.items() for _ in range(num)];s=sorted(sum(v)/(len(d)*2) for v in itertools.product(d,repeat=len(d)))
            self.assertEqual(v.empirical(hist),[s[math.ceil(len(s)*p)-1] for p in (.025,.975)])
