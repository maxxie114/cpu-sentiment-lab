from collections import Counter
import itertools
import math
import unittest
import verify_depth_results as v


class VerifyStudy(unittest.TestCase):
    def test_public_study(self):
        r,clocks,law=v.verify();self.assertEqual(len(clocks),6);self.assertEqual(sum(law.values()),872)

    def test_known_small_laws(self):
        for draws in [[-1,1,1,3],[1,2,2,2],[-3,-1,0,1,3],[0,0,0],[0,1,-2]]:
            n=len(draws);samples=sorted(sum(w)/(3*n) for w in itertools.product(draws,repeat=n))
            self.assertEqual(v.discrete(Counter(draws),n),[samples[math.ceil(len(samples)*q)-1] for q in (.025,.975)])

    def test_invalid_law(self):
        for bad in ({-4:2},{0:True,1:1},{0:1},{0:-1,1:3}):
            with self.assertRaises(ValueError):v.discrete(bad,2)

    def test_incomplete_receipt_cannot_be_refunded(self):
        c={};total=0.
        for j in range(27):
            m=dict(prior=total,max_s=180.,binding='b');c[f'{j:04d}.open']=m
            if j==2:total+=180.;continue
            c[f'{j:04d}.closed']=dict(opening=v.sha(v.canonical(m)),elapsed=1.);total+=1.
        self.assertEqual(v.clock(c,'b',2400),(206.,[2]))
        c['0003.open']['prior']=2.
        with self.assertRaisesRegex(ValueError,'carry'):v.clock(c,'b',2400)

    def test_replay_prefix_corruption(self):
        rd=lambda name:__import__('json').loads((v.ROOT/name).read_bytes())
        data=rd('execution.json')['503-depth6'];data['records'][8]['trace']='0'*64
        with self.assertRaisesRegex(ValueError,'paired trace'):
            v.arm(503,rd('depth/protocol.json'),rd('depth/freeze.json')['arms']['503-depth6'],data)

    def test_incorrect_recovered_clock(self):
        rd=lambda name:__import__('json').loads((v.ROOT/name).read_bytes())
        data=rd('execution.json')['503-depth6'];data['clock']['0003.open']['prior']-=180.
        with self.assertRaisesRegex(ValueError,'ledger carry'):
            v.arm(503,rd('depth/protocol.json'),rd('depth/freeze.json')['arms']['503-depth6'],data)

    def test_bad_correction_direction(self):
        rd=lambda name:__import__('json').loads((v.ROOT/name).read_bytes())
        r=rd('depth/report.json');r['by_seed'][0]['corrected']+=1
        with self.assertRaisesRegex(ValueError,'pair'):v.contrast(r,rd('depth/audit.json'))

    def test_invalid_pattern(self):
        rd=lambda name:__import__('json').loads((v.ROOT/name).read_bytes())
        a=rd('depth/audit.json');a['patterns']={'1+-':872}
        with self.assertRaisesRegex(ValueError,'patterns'):v.contrast(rd('depth/report.json'),a)
