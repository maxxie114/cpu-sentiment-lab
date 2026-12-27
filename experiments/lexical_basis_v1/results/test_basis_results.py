import unittest,math,itertools
import verify_basis_results as v

class Records(unittest.TestCase):
    def setUp(self):
        self.s=v.read(v.HERE/'protocol.json');self.ex,self.fr,self.m,self.rc,self.q,self.a,self.p=[v.read(v.EVIDENCE/(k+'.json')) for k in ('execution','freeze','marker','receipt','report','audit','previous-report')];self.lines=(v.EVIDENCE/'training.log').read_text().splitlines();self.one=self.ex['arms']['601-aligned']
    def history(self):
        self.fr['execution']=v.sha(self.ex);return v.histories(self.s,self.ex,self.fr,self.lines)
    def outcome(self):v.outcomes(self.s,self.q,self.a,self.p)
    def links(self):v.links(self.s,self.ex,self.fr,self.m,self.rc,self.q,self.a,self.p)
    def test_complete(self):self.assertEqual(v.run()[0]['states'],8)
    def test_time(self):
        self.one['ledger']['0001.open']['prior']+=.1
        with self.assertRaisesRegex(ValueError,'reservation'):self.history()
    def test_unclosed(self):
        del self.one['ledger']['0001.closed']
        with self.assertRaises(ValueError):self.history()
    def test_changed_policy(self):
        self.s['basis']['basis_digests']['aligned']='other'
        with self.assertRaises(ValueError):self.history()
    def test_trace(self):
        self.one['records'][1]['trace']='a'*64
        with self.assertRaisesRegex(ValueError,'control stream'):self.history()
    def test_state_parent(self):
        self.one['records'][0]['payload']='0'*64
        with self.assertRaisesRegex(ValueError,'state link'):self.history()
    def test_admission(self):
        self.lines[1]='next 601-aligned 100 1177000000'
        with self.assertRaisesRegex(ValueError,'space'):self.history()
    def test_historical_cache(self):
        self.m['prior_caches']['601']='other'
        with self.assertRaisesRegex(ValueError,'control cache'):self.links()
    def test_original_test(self):
        self.fr['original_test_opened']=True
        with self.assertRaisesRegex(ValueError,'scope'):self.links()
    def test_prior_endpoint(self):
        self.p['models']['0-601-matched_block']['correct']+=1
        with self.assertRaisesRegex(ValueError,'unweighted'):self.outcome()
    def test_loss(self):
        self.q['pooled']['rotated']['ce']+=.01
        with self.assertRaisesRegex(ValueError,'pooled'):self.outcome()
    def test_delta(self):
        self.q['contrasts']['aligned_minus_rotated']['difference']*=-1
        with self.assertRaisesRegex(ValueError,'effect'):self.outcome()
    def test_seeds(self):
        self.q['contrasts']['aligned_minus_rotated']['seeds']['607']['fixed']+=1
        with self.assertRaisesRegex(ValueError,'switches'):self.outcome()
    def test_patterns(self):
        self.a['patterns']['aligned_minus_uniform']={'00':1174}
        with self.assertRaisesRegex(ValueError,'patterns'):self.outcome()
    def test_repeated_predictions(self):
        self.a['new_decisions']=7050
        with self.assertRaisesRegex(ValueError,'decision count'):self.outcome()
    def test_gate(self):
        self.q['consider_replication']=True
        with self.assertRaisesRegex(ValueError,'decision'):self.outcome()
    def test_coverage(self):
        self.s['sample']['methods']['matched_block']['exposed_phrases_left']=1
        with self.assertRaises(ValueError):v.verify(self.s)
    def test_convolution(self):
        laws=[{'++':1,'0-':1,'--':1,'00':1},{'00':2},{'-+':2,'0+':1},{'+-':1,'0+':1,'--':1}]
        for h in laws:
            u=[z.count('+')-z.count('-') for z,t in h.items() for _ in range(t)];n=len(u);vls=sorted(sum(z)/(n*2) for z in itertools.product(u,repeat=n));self.assertEqual(v.convolve(h),[vls[math.ceil(q*len(vls))-1] for q in (.025,.975)])
    def test_pretraining_label(self):
        self.s['teacher_supervision']=False
        with self.assertRaisesRegex(ValueError,'scope'):self.links()
    def test_fold_error(self):
        self.one['merge']['max_abs_error']=.0002
        with self.assertRaisesRegex(ValueError,'fold precision'):self.history()
    def test_wrong_student(self):
        self.one['merge']['folded']=self.one['done']['model']
        with self.assertRaisesRegex(ValueError,'folded model'):self.history()
    def test_zero_shared_update(self):
        self.one['merge']['update_l2']=0.
        with self.assertRaisesRegex(ValueError,'fold precision'):self.history()
    def test_distribution(self):
        for name,row in self.a['patterns'].items():self.assertLessEqual(max(abs(x-y) for x,y in zip(v.convolve(row),self.q['contrasts'][name]['interval'])),.003)
    def test_coverage_history(self):
        z=v.read(v.EVIDENCE/'coverage.json');z['counts']='bad'
        with self.assertRaisesRegex(ValueError,'coverage history'):v.coverage(self.s,self.q,z)
    def test_coverage_pair(self):
        z=v.read(v.EVIDENCE/'coverage.json');z['groups']['covered']['paired']['601-aligned_minus_uniform']['fixed']+=1
        with self.assertRaisesRegex(ValueError,'slice switches'):v.coverage(self.s,self.q,z)
    def test_coverage_loss(self):
        z=v.read(v.EVIDENCE/'coverage.json');z['groups']['missing']['models']['607-aligned']['sum_ce']+=.1
        with self.assertRaisesRegex(ValueError,'slice total'):v.coverage(self.s,self.q,z)
    def test_exhaustive(self):
        z=v.read(v.EVIDENCE/'coverage.json');z['groups']['missing']['roots']-=1
        with self.assertRaisesRegex(ValueError,'coverage sizes'):v.coverage(self.s,self.q,z)
