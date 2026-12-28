import unittest
import numpy as np
from train import plans

class ScheduleTests(unittest.TestCase):
    def test_matched_schedule_and_only_gold_replay(self):
        class C:pass
        c=C();c.info={'gold_fit':6,'pool':11};c.chunks=np.array([1,2,3,1,2,3]+[1,2,3,4,2,1,3,4,1,2,3]);c.y=np.array([0,0,0,1,1,1]+[-1]*11);c.target=np.array([0,0,0,1,1,1]+[.9,.1,.6,.4,.8,.2,.7,.3,.9,.1,.5])
        replay,epochs,summary=plans(c,8)
        self.assertTrue(np.all((replay>=0)&(replay<6)))
        self.assertTrue(np.array_equal(c.y[replay[6:]],c.target[6:]>=.5))
        self.assertEqual(len(epochs),6)
        for ep in epochs:self.assertEqual(sorted(i for b in ep['batches'] for i in b),list(range(17)))
        self.assertEqual(summary['steps'],sum(len(ep['batches']) for ep in epochs))
if __name__=='__main__':unittest.main()
