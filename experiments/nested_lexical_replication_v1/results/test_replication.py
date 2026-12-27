import math,itertools,unittest
import verify_replication as v
class Records(unittest.TestCase):
    def setUp(self):
        self.s=v.read(v.ROOT/'protocol.json');self.t,self.ex,self.fr,self.m,self.rc,self.q,self.a=[v.read(v.E/(k+'.json')) for k in ('targets','execution','freeze','marker','receipt','report','audit')];self.lines=(v.E/'training.log').read_text().splitlines();self.one=self.ex['arms']['1-601-aligned'];self.first=self.t['folds']['1']
    def teachers(self):return v.teachers(self.s,self.t,(v.E/'targets.log').read_text().splitlines())
    def training(self):
        self.fr['execution']=v.sha(self.ex);return v.training(self.s,self.t,self.ex,self.fr,self.lines)
    def outcome(self):v.outcomes(self.s,self.q,self.a)
    def links(self):v.lineage(self.s,self.ex,self.fr,self.m,self.rc,self.q,self.a)
    def test_all(self):self.assertEqual(v.run()[2]['steps'],28536)
    def test_pilot(self):
        self.q['pilot_included']=True
        with self.assertRaises(ValueError):self.outcome()
    def test_fold0(self):
        self.s['folds']['0']=self.s['folds']['3']
        with self.assertRaises(ValueError):v.validate(self.s)
    def test_prior_mismatch(self):
        self.s['folds']['4']['extra_drops']=0
        with self.assertRaises(ValueError):v.validate(self.s)
    def test_query_double_count(self):
        self.s['folds']['2']['queries']+=1
        with self.assertRaises(ValueError):self.outcome()
    def test_rotation_assignment(self):
        self.first['summary']['changed']=0
        with self.assertRaisesRegex(ValueError,'variation'):self.teachers()
    def test_inner_fit(self):
        self.first['parts'][1]['fit_hash']='bad'
        with self.assertRaisesRegex(ValueError,'membership'):self.teachers()
    def test_teacher_bound(self):
        self.first['parts'][2]['numerics']['min_abs_margin']=0
        with self.assertRaisesRegex(ValueError,'solver'):self.teachers()
    def test_cross_fold(self):
        self.t['folds']['2']=self.first
        with self.assertRaises(ValueError):self.teachers()
    def test_open_clock(self):
        del self.one['ledger']['0001.closed']
        with self.assertRaisesRegex(ValueError,'ledger'):self.training()
    def test_budget_carry(self):
        self.one['ledger']['0001.open']['prior']+=.001
        with self.assertRaisesRegex(ValueError,'charge'):self.training()
    def test_bad_midpoint(self):
        self.one['midpoint']['stats']='0'*64
        with self.assertRaisesRegex(ValueError,'terminal record'):self.training()
    def test_bad_state(self):
        self.one['terminal']['payload']='bad'
        with self.assertRaisesRegex(ValueError,'terminal state'):self.training()
    def test_bad_dropout(self):
        self.ex['arms']['1-601-rotated']['terminal']['rng']='0'*64
        with self.assertRaisesRegex(ValueError,'matched triplet'):self.training()
    def test_swap_terminal(self):
        self.fr['models']['1-601-uniform']=self.fr['models']['1-601-aligned']
        with self.assertRaisesRegex(ValueError,'study size'):self.training()
    def test_storage(self):
        self.lines[1]='next 1-601-aligned 13 1369500000'
        with self.assertRaisesRegex(ValueError,'disk margin'):self.training()
    def test_label_trace(self):
        self.one['done']['target']=self.one['midpoint']['target']
        with self.assertRaisesRegex(ValueError,'target trace'):self.training()
    def test_test_flag(self):
        self.m['original_test_opened']=True
        with self.assertRaisesRegex(ValueError,'evaluation scope'):self.links()
    def test_wrong_cache(self):
        self.rc['caches']['1-601-aligned']='bad'
        with self.assertRaisesRegex(ValueError,'inventory'):self.links()
    def test_decisions(self):
        self.a['decisions']-=1
        with self.assertRaisesRegex(ValueError,'population'):self.outcome()
    def test_paired_sign(self):
        self.q['pooled']['contrasts'][v.KEYS[0]]['lost']+=1
        with self.assertRaisesRegex(ValueError,'contrast'):self.outcome()
    def test_wrong_loss(self):
        self.q['folds']['1']['methods']['aligned']['ce']+=.01
        with self.assertRaisesRegex(ValueError,'method totals'):self.outcome()
    def test_bad_patterns(self):
        self.a['patterns']['2'][v.KEYS[1]]={'00':1199}
        with self.assertRaisesRegex(ValueError,'joint patterns'):self.outcome()
    def test_wrong_start(self):
        self.q['folds']['4']['contrasts'][v.KEYS[2]]['seeds']['607']['fixed']+=1
        with self.assertRaisesRegex(ValueError,'seed differences'):self.outcome()
    def test_interval(self):
        self.q['pooled']['contrasts'][v.KEYS[0]]['interval']=[1.,-1.]
        with self.assertRaisesRegex(ValueError,'interval'):self.outcome()
    def test_gate(self):
        self.q['replicated']=not self.q['replicated']
        with self.assertRaisesRegex(ValueError,'replication decision'):self.outcome()
    def test_histogram_gate(self):
        self.a['gate']['fold_consistency']=not self.a['gate']['fold_consistency']
        with self.assertRaisesRegex(ValueError,'replication decision'):self.outcome()
    def test_empirical(self):
        z=[{'++':1,'0-':1,'00':1},{'--':1,'-+':1}];a=sorted((sum(x)+sum(y))/10 for x in itertools.product([2,-1,0],repeat=3) for y in itertools.product([-2,0],repeat=2));self.assertEqual(v.convolution(z),[a[math.ceil(p*len(a))-1] for p in (.025,.975)])
    def test_no_effect(self):self.assertEqual(v.convolution([{'-+':5},{'00':4}]),[0.,0.])
