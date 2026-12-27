import unittest,math,itertools
import verify_center_results as v
class Public(unittest.TestCase):
    def setUp(self):
        load=lambda k:v.read(v.ROOT/(k+'.json'));self.q=load('report');self.s=load('protocol');self.a=load('audit');self.f=load('freeze');self.k='plus_minus_parent'
    def pair(self):v.art(self.k,self.q['contrasts'][self.k],self.q['endpoints'],self.a['patterns'][self.k])
    def test_all(self):v.verify()
    def test_damaged_midpoint(self):
        self.f['geometry']['557']['midpoint_max_error']=.2
        with self.assertRaisesRegex(ValueError,'midpoint'):v.geometry(self.s,self.f)
    def test_wrong_distance(self):
        self.f['geometry']['563']['plus_squared']*=2
        with self.assertRaisesRegex(ValueError,'distance'):v.geometry(self.s,self.f)
    def test_collision(self):
        self.f['models']['557-minus']=self.s['inputs']['parent']
        with self.assertRaisesRegex(ValueError,'model identity'):v.geometry(self.s,self.f)
    def test_count(self):
        self.q['endpoints']['parent']['correct']+=1
        with self.assertRaises(ValueError):self.pair()
    def test_sign(self):
        self.q['contrasts'][self.k]['mean']*=-1
        with self.assertRaises(ValueError):self.pair()
    def test_incorrect_ce(self):
        self.q['contrasts'][self.k]['mean_ce_change']+=.1
        with self.assertRaises(ValueError):self.pair()
    def test_changed_pattern(self):
        self.a['patterns'][self.k]={'2+':872}
        with self.assertRaises(ValueError):self.pair()
    def test_sd(self):
        self.q['contrasts'][self.k]['sd']+=.001
        with self.assertRaises(ValueError):self.pair()
    def test_behavior(self):
        self.q['diagnostic']['563-minus']['student']['interaction']['mean']+=.1
        with self.assertRaisesRegex(ValueError,'interaction'):v.diagnostics(self.q,self.a)
    def test_prior_comparison(self):
        self.q['diagnostic']['557-plus']['teacher']['but_reversals']-=3
        with self.assertRaisesRegex(ValueError,'common teacher'):v.diagnostics(self.q,self.a)
    def test_stop(self):
        self.q['decision']['continue_direction']=True
        with self.assertRaisesRegex(ValueError,'stop'):v.gate(self.q)
    def test_gate_rejects_wrong_criterion(self):
        self.q['decision']['checks']['both_improve']=True
        with self.assertRaises(ValueError):v.gate(self.q)
    def test_law(self):
        h={'++':1,'--':2,'0+':1};samples=sorted(sum(x)/8 for x in itertools.product([2,-2,-2,1],repeat=4));self.assertEqual(v.distribution(h),[samples[math.ceil(len(samples)*q)-1] for q in (.025,.975)])
        self.assertEqual(v.distribution({'00':5}),[0.,0.])
