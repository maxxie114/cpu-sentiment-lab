import itertools,math,unittest
from pathlib import Path
import verify_span_net_results as v
from span_strata import binned,coverage,match,masks

class Evidence(unittest.TestCase):
    def setUp(self):
        load=lambda n:v.read(v.BASE/(n+'.json'));self.s=load('protocol');self.pr=load('prior-audit');self.q=load('report');self.a=load('audit');self.z=load('strata');self.x=load('execution');self.f=load('freeze');self.l=(v.BASE/'training.log').read_text().splitlines()
    def train(self):return v.training(self.s,self.f,self.x,self.l)
    def metrics(self):return v.outcomes(self.s,self.q,self.a)
    def test_complete(self):self.assertEqual(v.verify()[1]['decisions'],24188)
    def test_prior_index(self):
        self.pr['folds'][3]['methods']['placebo']['fit_hash']='wrong'
        with self.assertRaises(ValueError):v.roster(self.s,self.pr)
    def test_unmatched_count(self):
        self.s['folds'][1]['methods']['matched_block']['exposed_phrases_left']=0
        with self.assertRaises(ValueError):v.roster(self.s,self.pr)
    def test_clock(self):
        self.x['arms']['0-601-placebo']['clock']['0002.open']['prior']+=.01
        with self.assertRaises(ValueError):self.train()
    def test_unclosed(self):
        del self.x['arms']['1-601-placebo']['clock']['0001.closed']
        with self.assertRaises(ValueError):self.train()
    def test_trace(self):
        self.x['arms']['0-601-placebo']['records'][0]['trace']='wrong'
        with self.assertRaisesRegex(ValueError,'paired RNG'):self.train()
    def test_payload(self):
        self.x['arms']['1-607-placebo']['records'][0]['payload']='wrong'
        with self.assertRaises(ValueError):self.train()
    def test_disk(self):
        self.l[1]=self.l[1].split('free')[0]+'free 5 required 1756000000'
        with self.assertRaisesRegex(ValueError,'admission'):self.train()
    def test_duplicate_model(self):
        self.f['arms']['2-601-placebo']['model']=self.f['arms']['2-601-matched_block']['model']
        with self.assertRaises(ValueError):self.train()
    def test_swapped_deltas(self):
        self.q['mean']*=-1
        with self.assertRaises(ValueError):self.metrics()
    def test_fold_count(self):
        self.q['by_fold'][0]['lost']+=1
        with self.assertRaises(ValueError):self.metrics()
    def test_seed(self):
        self.q['by_seed'][0]['seed']=607
        with self.assertRaises(ValueError):self.metrics()
    def test_log_loss(self):
        self.q['pooled']['placebo']['cross_entropy']+=.0001
        with self.assertRaises(ValueError):self.metrics()
    def test_pattern(self):
        self.a['patterns'][0]={'1+':1175}
        with self.assertRaises(ValueError):self.metrics()
    def test_joint_convolution(self):
        x=[-1,1,2];z=[-2,0];vals=sorted((sum(a)+sum(b))/10 for a in itertools.product(x,repeat=3) for b in itertools.product(z,repeat=2));hist=[{'0-':1,'+0':1,'++':1},{'--':1,'+-':1}]
        self.assertEqual(v.discrete(hist),[vals[math.ceil(len(vals)*p)-1] for p in (.025,.975)]);self.assertEqual(v.discrete([{'00':5}]),[0.,0.])
    def test_band(self):
        self.z['bands']['none']['results']['601']['fixed']+=1
        with self.assertRaises(ValueError):v.strata(self.q,self.z)
    def test_band_boundaries(self):
        self.assertEqual([binned(i,10) for i in (0,4,5,8,9,10)],['none','below_half','half_to_90','half_to_90','at_least_90','at_least_90'])
        with self.assertRaises(ValueError):binned(11,10)
    def test_order_and_exact_matching(self):
        q=(1,2,3,4,5);words={(1,2,3,4):1,(2,3,4):0,(1,2,4,3):1,(2,3,4,5):0};a=coverage(q,words);self.assertEqual(a,{(1,2,3,4),(2,3,4,5)});self.assertEqual(match(words,a),({(1,2,3,4)},{(1,2,4,3)}))
    def test_noninteger(self):
        with self.assertRaises(ValueError):masks([True,False],[1,0])
