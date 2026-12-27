import math,itertools,unittest
import verify_lexical_results as v

class Evidence(unittest.TestCase):
    def setUp(self):
        self.s=v.read(v.E.parent/'protocol.json');self.a,self.f,self.g,self.q,self.p=[v.read(v.E/(k+'.json')) for k in ('audit','freeze','features','report','patterns')];self.lines=(v.E/'training.log').read_text().splitlines();self.fit=next(iter(self.f['fits'].values()))['ratio'];self.z=self.q['policies']['matched_block']['all']
    def invalid_fit(self):
        with self.assertRaises(ValueError):v.fit_checks(self.s,self.f,self.g,self.lines)
    def invalid(self):
        with self.assertRaises(ValueError):v.outcomes(self.s,self.q,self.p,self.a)
    def test_pins(self):self.assertTrue(v.run()[1]['consider_transfer'])
    def test_six_residuals(self):
        self.s['folds'][1]['methods']['matched_block']['residual']=0
        with self.assertRaises(ValueError):v.validate(self.s)
    def test_membership(self):self.fit['fit_hash']='wrong';self.invalid_fit()
    def test_feature_count(self):self.fit['width']-=1;self.invalid_fit()
    def test_duplicate_ledger(self):self.lines[2]=self.lines[1];self.invalid_fit()
    def test_sign_bound(self):self.fit['numerics']['min_abs_margin']=0.;self.invalid_fit()
    def test_gradient(self):self.fit['numerics']['newton']['gradient']=.001;self.invalid_fit()
    def test_quasi(self):self.fit['numerics']['lbfgs']['objective']+=.01;self.invalid_fit()
    def test_deviation(self):self.fit['numerics']['max_margin_gap']=.01;self.invalid_fit()
    def test_gate(self):self.q['consider_transfer']=False;self.invalid()
    def test_policy(self):self.q['policies'].pop('purged');self.invalid()
    def test_model(self):self.z['methods']['student']['correct']+=1;self.invalid()
    def test_loss(self):self.z['methods']['ratio_pool']['ce']+=.01;self.invalid()
    def test_lexical_not_doubled(self):self.z['methods']['plain']['n']*=2;self.invalid()
    def test_overall_seed(self):self.z['methods']['ratio_pool']['starts']['601']['correct']-=1;self.invalid()
    def test_seed_switch(self):self.z['pairs'][v.KEYS[0]]['starts']['607']['lost']+=1;self.invalid()
    def test_history(self):self.s['controls']['0-601-matched_block']['earlier']['correct']-=1;self.invalid()
    def test_coverage(self):self.p['matched_block'][4][v.KEYS[0]]['00']-=1;self.invalid()
    def test_interval(self):self.z['pairs'][v.KEYS[0]]['interval']=[1.,0.];self.invalid()
    def test_sensitivity(self):self.q['changed']['ratio_pool']+=1;self.invalid()
    def test_control_drift(self):self.q['changed']['student']=1;self.invalid()
    def test_convolution(self):
        bins=[{v.KEYS[0]:{'0+':1,'--':1,'00':1}},{v.KEYS[0]:{'+-':1,'++':1}}];pts=sorted((sum(a)+sum(b))/10 for a in itertools.product([1,-2,0],repeat=3) for b in itertools.product([0,2],repeat=2));self.assertEqual(v.quantiles(bins),[pts[math.ceil(p*len(pts))-1] for p in (.025,.975)])
    def test_no_variation(self):self.assertEqual(v.quantiles([{v.KEYS[0]:{'00':5}}]),[0.,0.])
