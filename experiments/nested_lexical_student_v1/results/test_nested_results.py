import unittest,math,itertools
import verify_nested_results as v

class Records(unittest.TestCase):
    def setUp(self):
        self.s=v.read(v.HERE/'protocol.json');self.ex,self.fr,self.m,self.rc,self.q,self.a,self.p=[v.read(v.EVIDENCE/(k+'.json')) for k in ('execution','freeze','marker','receipt','report','audit','previous-report')];self.lines=(v.EVIDENCE/'training.log').read_text().splitlines();self.t=v.read(v.EVIDENCE/'targets.json');self.one=self.ex['arms']['601-aligned']
    def history(self):
        self.fr['execution']=v.sha(self.ex);return v.histories(self.s,self.ex,self.fr,self.lines,self.t)
    def outcome(self):v.outcomes(self.s,self.q,self.a,self.p)
    def links(self):v.links(self.s,self.ex,self.fr,self.m,self.rc,self.q,self.a,self.p)
    def test_complete(self):self.assertEqual(v.run()[0]['states'],4)
    def test_time(self):
        self.one['ledger']['0001.open']['prior']+=.1
        with self.assertRaisesRegex(ValueError,'reservation'):self.history()
    def test_unclosed(self):
        del self.one['ledger']['0001.closed']
        with self.assertRaises(ValueError):self.history()
    def test_changed_policy(self):
        self.t['summary']['digests']['aligned']='other'
        with self.assertRaises(ValueError):self.history()
    def test_trace(self):
        self.one['records'][0]['trace']='a'*64
        with self.assertRaisesRegex(ValueError,'control stream'):self.history()
    def test_state_parent(self):
        self.one['records'][0]['payload']='bad'
        with self.assertRaisesRegex(ValueError,'state'):self.history()
    def test_admission(self):
        self.lines[1]='next 601-aligned 100 1079500000'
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
        self.q['consider_replication']=False
        with self.assertRaisesRegex(ValueError,'decision'):self.outcome()
    def test_coverage(self):
        self.s['sample']['methods']['matched_block']['exposed_phrases_left']=1
        with self.assertRaises(ValueError):v.verify(self.s)
    def test_convolution(self):
        laws=[{'++':1,'0-':1,'--':1,'00':1},{'00':2},{'-+':2,'0+':1},{'+-':1,'0+':1,'--':1}]
        for h in laws:
            u=[z.count('+')-z.count('-') for z,t in h.items() for _ in range(t)];n=len(u);vls=sorted(sum(z)/(n*2) for z in itertools.product(u,repeat=n));self.assertEqual(v.convolve(h),[vls[math.ceil(q*len(vls))-1] for q in (.025,.975)])
    def test_distribution(self):
        for name,row in self.a['patterns'].items():self.assertLessEqual(max(abs(a-b) for a,b in zip(v.convolve(row),self.q['contrasts'][name]['interval'])),1/2350+1e-14)
    def inner(self):return v.teachers(self.s,self.t,(v.EVIDENCE/'targets.log').read_text().splitlines())
    def test_target_count(self):
        self.t['parts'][1]['query']-=1
        with self.assertRaisesRegex(ValueError,'coverage'):self.inner()
    def test_membership(self):
        self.t['parts'][0]['fit_hash']='wrong'
        with self.assertRaisesRegex(ValueError,'roster'):self.inner()
    def test_variation(self):
        self.t['summary']['mean_abs_change']=0.
        with self.assertRaisesRegex(ValueError,'variation'):self.inner()
    def test_margins(self):
        self.t['parts'][0]['numerics']['min_abs_margin']=0.
        with self.assertRaisesRegex(ValueError,'margin'):self.inner()
    def test_solvers(self):
        self.t['parts'][0]['numerics']['lbfgs']['objective']+=1
        with self.assertRaisesRegex(ValueError,'solver'):self.inner()
    def test_target_separation(self):
        self.t['summary']['digests']['aligned']=self.t['summary']['digests']['rotated']
        with self.assertRaisesRegex(ValueError,'digests'):self.inner()
    def test_midpoint_not_checkpoint(self):
        self.one['records'].append(self.one['midpoint'])
        with self.assertRaisesRegex(ValueError,'terminal only'):self.history()
    def test_midpoint_mutation(self):
        self.one['midpoint']['stats']='0'*64
        with self.assertRaisesRegex(ValueError,'completion'):self.history()
    def test_target_stream(self):
        self.one['done']['soft']=self.one['midpoint']['soft']
        with self.assertRaisesRegex(ValueError,'soft label'):self.history()
    def test_nomination(self):
        self.s['nominee']='promote'
        with self.assertRaises(ValueError):v.verify(self.s)
    def test_between_gate_thresholds(self):
        self.q['gate']['net_both']=False
        with self.assertRaisesRegex(ValueError,'decision'):self.outcome()
