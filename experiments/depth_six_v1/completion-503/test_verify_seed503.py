import unittest
import verify_seed503 as v


class Continuation(unittest.TestCase):
    def setUp(self):
        e=v.HERE/'evidence'
        self.h,self.c,self.t,self.d=[v.read(e/(key+'.json')) for key in ('new-records','new-time-receipts','trace-suffix','done')]
        self.log=(e/'depth-04.log').read_text()

    def check(self):return v.verify_delta(self.h,self.c,self.t,self.d,self.log)

    def test_complete(self):self.assertEqual(self.check(),2394.5927058720117)
    def test_prior_cost_not_reset(self):
        self.c['0018.open']['prior']-=360.
        with self.assertRaisesRegex(ValueError,'carry'):self.check()
    def test_skip_a_checkpoint(self):
        self.h.pop(1)
        with self.assertRaisesRegex(ValueError,'boundaries'):self.check()
    def test_swap_control(self):
        self.h[0]['trace']=self.h[1]['trace']
        with self.assertRaisesRegex(ValueError,'unpaired'):self.check()
    def test_payload(self):
        self.h[0]['payload']='1'*64
        with self.assertRaisesRegex(ValueError,'broken chain'):self.check()
    def test_missing_export(self):
        self.c.pop('0031.closed')
        with self.assertRaisesRegex(ValueError,'missing closing'):self.check()
    def test_export_beyond_limit(self):
        self.c['0031.closed']['elapsed']=6.
        with self.assertRaisesRegex(ValueError,'invalid close'):self.check()
    def test_endpoint(self):
        self.d['endpoint']='0'*64
        with self.assertRaisesRegex(ValueError,'terminal receipt'):self.check()
    def test_log(self):
        self.log=self.log.replace('committed 503 depth6 3220','committed 503 depth6 3221')
        with self.assertRaisesRegex(ValueError,'log'):self.check()


if __name__=='__main__':unittest.main()
