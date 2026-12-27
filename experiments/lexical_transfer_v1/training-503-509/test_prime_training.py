import unittest
import verify_prime_training as v


class TrainingEvidence(unittest.TestCase):
    def setUp(self):
        self.spec=v.schedule(v.read(v.BASE/'protocol.json'));self.r,self.logs=v.load_arm(503)
        self.pin=v.read(v.BASE/'completions.json')['503']

    def check(self):return v.verify_arm(self.spec,self.r,503,self.logs,self.pin)

    def test_first_seed(self):self.assertTrue(0<self.check()<1500)

    def test_second_seed(self):
        r,logs=v.load_arm(509);pin=v.read(v.BASE/'completions.json')['509']
        self.assertTrue(v.verify_arm(self.spec,r,509,logs,pin)<1500)

    def test_omitted_non_saved_prefix(self):
        del self.r['recorded_prefixes']['460']
        with self.assertRaisesRegex(ValueError,'paired traces'):self.check()

    def test_clock_carry(self):
        self.r['clock']['0009.open']['prior']=0.
        with self.assertRaisesRegex(ValueError,'carry'):self.check()

    def test_missing_export(self):
        del self.r['clock']['0009.closed']
        with self.assertRaisesRegex(ValueError,'incomplete ledger'):self.check()

    def test_faked_record(self):
        self.r['records'][6]['payload']='0'*64
        with self.assertRaisesRegex(ValueError,'broken chain'):self.check()

    def test_swapped_rng(self):
        self.r['done']['rng']='1'*64
        with self.assertRaisesRegex(ValueError,'final RNG'):self.check()

    def test_training_and_control_must_differ(self):
        self.r['done']['endpoint']=self.spec['origin']['503']['control']
        with self.assertRaisesRegex(ValueError,'control identity'):self.check()

    def test_missing_window(self):
        self.logs.pop()
        with self.assertRaisesRegex(ValueError,'window count'):self.check()

    def test_skipped_checkpoint(self):
        self.r['records'].pop(5)
        with self.assertRaisesRegex(ValueError,'checkpoint inventory'):self.check()

    def test_changed_log(self):
        self.logs[0]=self.logs[0].replace('prime 3450','prime 3451')
        with self.assertRaisesRegex(ValueError,'reported progression'):self.check()

    def test_changed_protocol(self):
        self.spec['per_seed_cap_s']=2000.
        with self.assertRaisesRegex(ValueError,'protocol changed'):v.schedule(self.spec)

    def test_alignment_math(self):
        self.r['lexical_alignment']['4830']['delta']+=.01
        with self.assertRaisesRegex(ValueError,'alignment arithmetic'):self.check()

    def test_missing_alignment(self):
        del self.r['lexical_alignment']['690']
        with self.assertRaisesRegex(ValueError,'alignment inventory'):self.check()

    def test_changed_priming_log(self):
        self.logs[0]=self.logs[0].replace('steps 12','steps 13')
        with self.assertRaisesRegex(ValueError,'priming record'):self.check()

    def test_target_must_be_independent(self):
        q=self.r['done'];q['priming']['after']=q['priming']['target'];self.pin=self.r['done_sha256']=v.sha(v.encoded(q))
        with self.assertRaisesRegex(ValueError,'lexical hash'):self.check()
