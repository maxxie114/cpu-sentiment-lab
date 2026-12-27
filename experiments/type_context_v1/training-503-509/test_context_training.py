import unittest
import verify_context_training as v


class TrainingEvidence(unittest.TestCase):
    def setUp(self):
        self.spec=v.schedule(v.read(v.BASE/'protocol.json'));self.r,self.logs=v.load_arm(503)
        self.pin='66ba90961e387c795d399f3d0f39a96eee6794a49ff912c75ae45a46462505d6'

    def check(self):return v.verify_arm(self.spec,self.r,503,self.logs,self.pin)

    def test_resume(self):self.assertEqual(self.check(),1114.8135168799927)

    def test_second_seed(self):
        r,logs=v.load_arm(509);pin=v.read(v.BASE/'completions.json')['509']
        self.assertTrue(v.verify_arm(self.spec,r,509,logs,pin)<1500)

    def test_omitted_non_saved_prefix(self):
        del self.r['recorded_prefixes']['460']
        with self.assertRaisesRegex(ValueError,'paired traces'):self.check()

    def test_clock_carry_after_resume(self):
        self.r['clock']['0009.open']['prior']=0.
        with self.assertRaisesRegex(ValueError,'carry'):self.check()

    def test_missing_export(self):
        del self.r['clock']['0020.closed']
        with self.assertRaisesRegex(ValueError,'incomplete ledger'):self.check()

    def test_faked_record(self):
        self.r['records'][7]['payload']='0'*64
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
        self.r['records'].pop(8)
        with self.assertRaisesRegex(ValueError,'checkpoint inventory'):self.check()

    def test_changed_log(self):
        self.logs[1]=self.logs[1].replace('context 2990','context 2991')
        with self.assertRaisesRegex(ValueError,'reported progression'):self.check()

    def test_changed_protocol(self):
        self.spec['per_seed_cap_s']=2000.
        with self.assertRaisesRegex(ValueError,'protocol changed'):v.schedule(self.spec)
