from collections import Counter
import itertools
import math
import unittest
import verify_context_results as v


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
        self.assertEqual(v.clock(c,'b',1500),(206.,[2]))
        c['0003.open']['prior']=2.
        with self.assertRaisesRegex(ValueError,'carry'):v.clock(c,'b',1500)

    def test_replay_prefix_corruption(self):
        rd=lambda name:__import__('json').loads((v.ROOT/name).read_bytes())
        data=rd('execution.json')['503-context'];data['records'][8]['trace']='0'*64
        with self.assertRaisesRegex(ValueError,'paired trace'):
            v.arm(503,rd('context/protocol.json'),rd('context/freeze.json')['arms']['503-context'],data)

    def test_incorrect_recovered_clock(self):
        rd=lambda name:__import__('json').loads((v.ROOT/name).read_bytes())
        data=rd('execution.json')['503-context'];data['clock']['0009.open']['prior']-=180.
        with self.assertRaisesRegex(ValueError,'ledger carry'):
            v.arm(503,rd('context/protocol.json'),rd('context/freeze.json')['arms']['503-context'],data)

    def test_bad_correction_direction(self):
        rd=lambda name:__import__('json').loads((v.ROOT/name).read_bytes())
        r=rd('context/report.json');r['by_seed'][0]['corrected']+=1
        with self.assertRaisesRegex(ValueError,'pair'):v.contrast(r,rd('context/audit.json'))

    def test_invalid_pattern(self):
        rd=lambda name:__import__('json').loads((v.ROOT/name).read_bytes())
        a=rd('context/audit.json');a['patterns']={'1+-':872}
        with self.assertRaisesRegex(ValueError,'patterns'):v.contrast(rd('context/report.json'),a)


    def test_control_trace_not_persisted(self):
        import json
        rd=lambda name:json.loads((v.ROOT/name).read_bytes())
        item=rd('execution.json')['509-context'];item['recorded_prefixes'].pop('460')
        with self.assertRaisesRegex(ValueError,'checked trace set'):
            v.arm(509,rd('context/protocol.json'),rd('context/freeze.json')['arms']['509-context'],item)

    def test_untouched_endpoint_rejected(self):
        import json
        rd=lambda name:json.loads((v.ROOT/name).read_bytes())
        item=rd('execution.json')['521-context'];spec=rd('context/protocol.json');done=item['done']
        done['endpoint']=spec['origin']['521']['control'];item['done_sha256']=v.sha(v.canonical(done))
        with self.assertRaisesRegex(ValueError,'control identity'):v.arm(521,spec,done,item)
