import json
import unittest
import verify_recovery as v


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        def read(k):return json.loads((v.HERE/'evidence'/(k+'.json')).read_bytes())
        self.spec,self.hist,self.clock,self.obs=map(read,('protocol','history','clock','observation'))

    def check(self):return v.verify_records(self.spec,self.hist,self.clock,self.obs)

    def test_snapshot(self):self.assertAlmostEqual(v.verify(),1573.608988926997)

    def test_missing_open(self):
        del self.clock['0002.open']
        with self.assertRaisesRegex(ValueError,'missing opening'):self.check()

    def test_unrecorded_refund(self):
        self.clock['0004.closed']=dict(opening=v.sha(v.canonical(self.clock['0004.open'])),elapsed=0.)
        with self.assertRaisesRegex(ValueError,'carry'):self.check()

    def test_late_close(self):
        self.clock['0017.closed']['elapsed']=180.01
        with self.assertRaisesRegex(ValueError,'bad close'):self.check()

    def test_wrong_payload(self):
        self.hist[1]['payload']='0'*64
        with self.assertRaisesRegex(ValueError,'link'):self.check()

    def test_last_record_change(self):
        self.hist[-1]['student']='0'*64
        with self.assertRaisesRegex(ValueError,'final record'):self.check()

    def test_signaled_wrong_rng(self):
        self.hist[3]['trace']=self.hist[4]['trace']
        with self.assertRaisesRegex(ValueError,'prefix'):self.check()

    def test_no_false_completion(self):
        self.obs['scored']=True
        with self.assertRaisesRegex(ValueError,'not a result'):self.check()


if __name__=='__main__':unittest.main()
