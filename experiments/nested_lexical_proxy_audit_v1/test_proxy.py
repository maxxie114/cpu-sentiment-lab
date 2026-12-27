"""Standard-library tests of the public evidence; no private caches required."""
import itertools,math,json,unittest
from anchors import ROOT,PLAN,FOLDS,PINS,VIEWS,CONTROLS,SEEDS,link,h,chain
from summaries import check,summarize,quantiles,validate_fold,transitions

class Distribution(unittest.TestCase):
    def test_exact_small(self):
        h=[{'++':1,'--':1,'-0':1},{'+0':1,'00':1}]
        z=sorted(sum(x)+sum(y) for x in itertools.product([2,-2,-1],repeat=3) for y in itertools.product([0,1],repeat=2))
        self.assertEqual(quantiles(h),[z[math.ceil(q*len(z))-1] for q in (.025,.975)])
    def test_opposite(self):self.assertEqual(quantiles([{'+-':100,'-+':100}]),[0,0])
    def test_stratified(self):self.assertEqual(quantiles([{'++':10},{'--':11}]),[-2,-2])
    def test_sparse(self):self.assertEqual(quantiles([{'00':500}]),[0,0])
    def test_counts(self):self.assertEqual(transitions({'+0':8,'0-':2,'--':4,'-+':7,'00':5}),[(8,11),(7,6)])
    def test_plan(self):self.assertEqual(h(ROOT/'PLAN.md'),PLAN)

class Evidence(unittest.TestCase):
    def setUp(self):
        self.r=json.loads((ROOT/'aggregate.json').read_bytes());self.rows=self.r['folds'];self.f=self.rows['1'];self.p=self.f['patterns']['rotated']
    def reject(self):
        with self.assertRaises(ValueError):validate_fold('1',self.f)
    def test_portable(self):
        v=check(self.r);self.assertEqual(v['roots'],4872);self.assertEqual(v['decisions'],9744)
        for c in CONTROLS:
            a=v['contrasts'][c];self.assertEqual(a['specificity']['net'],a['ratio']['net']-a['plain']['net'])
            for q in VIEWS:
                self.assertEqual(sum(x['net'] for x in a[q]['by_truth'].values()),v['policies']['aligned']['correct']-v['policies'][c]['correct'])
    def test_fold_zero(self):
        self.rows['0']=self.f
        with self.assertRaisesRegex(ValueError,'four folds'):check(self.r)
    def test_mismatched_fold(self):self.f['roots']-=1;self.reject()
    def test_solver(self):
        self.r['audit']['max_solver_margin_gap']=1e-2
        with self.assertRaisesRegex(ValueError,'independent checks'):check(self.r)
    def test_shift(self):self.f['agreement']['ratio']['aligned'][1]+=1;self.reject()
    def test_net(self):self.f['by_truth']['plain']['wrong']['changes']['uniform']['fixes'][1]+=1;self.reject()
    def test_truth(self):self.f['by_truth']['ratio']['wrong']['roots']+=1;self.reject()
    def test_loss(self):self.f['by_truth']['ratio']['right']['loss_sums']['aligned'][0]+=.01;self.reject()
    def test_magnitude(self):self.f['margins']['rotated']['601']['mean_abs']=-1;self.reject()
    def test_cosine(self):self.f['margins']['uniform']['607']['cosine']['ratio']=1.2;self.reject()
    def test_specificity(self):
        self.p['specificity']={'++':self.f['roots']};self.reject()
    def test_inventory(self):self.p['plain']['00']+=1;self.reject()
    def test_parent(self):
        self.r['parents']['students']['freeze']='bad'
        with self.assertRaisesRegex(ValueError,'prior pins'):check(self.r)
    def test_interval(self):
        self.r['net_intervals']['rotated']['ratio'][0]+=1
        with self.assertRaisesRegex(ValueError,'empirical quantiles'):check(self.r)
    def test_extra_matched(self):
        self.r['cohorts']['1']['additional_exclusions']=0
        with self.assertRaisesRegex(ValueError,'membership'):check(self.r)
