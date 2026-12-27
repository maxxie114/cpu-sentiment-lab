"""Portable checks, using invented sizes and signs only."""
import unittest,math,itertools,copy
import contracts as c

class Planning(unittest.TestCase):
    def test_counts(self):
        b=c.blueprint();self.assertEqual((b['arms'],b['inner_fits'],b['targets'],b['updates'],b['decisions']),(30,25,264840,33120,36282))
    def test_grid(self):
        x=c.names();self.assertEqual(len(set(x)),30)
        for i in range(0,30,3):
            t=[q.split('-') for q in x[i:i+3]];self.assertEqual(len({tuple(q[:2]) for q in t}),1);self.assertEqual({q[-1] for q in t},set(c.MODES))
    def test_no_pilot_index_reuse(self):self.assertIn('0-607-rotated',c.names());self.assertEqual(c.names()[6],'1-601-aligned')
    def test_parameters(self):self.assertEqual(sum(c.parameters().values()),1062786)
    def test_steps(self):self.assertEqual((c.FIT//192,c.FIT%192,math.ceil(c.FIT/192)*4),(275,168,1104))
    def test_short_batch_shuffled(self):
        x=[4+i%61 for i in range(c.FIT)];b=c.batches(x,2,601,0);c.shuffled_check(x,2,601,0,b);self.assertEqual(sorted(map(len,b)),[168]+[192]*275);self.assertNotEqual(len(b[-1]),168)
    def test_alternate_order(self):
        x=[3,4,5]*1000;b=c.batches(x,1,607,0);b[0][0],b[0][1]=b[0][1],b[0][0]
        with self.assertRaisesRegex(ValueError,'alternative sampler'):c.shuffled_check(x,1,607,0,b)
    def test_bad_index(self):
        with self.assertRaisesRegex(ValueError,'pass'):c.batches([10],0,601,4)
    def test_rate(self):
        x=[c.rate(i,1104) for i in range(1104)];self.assertAlmostEqual(x[0],.002/88);self.assertEqual(x[87:89],[.002,.002]);self.assertEqual(x[-1],.0004)
    def test_last_index(self):
        with self.assertRaisesRegex(ValueError,'rate'):c.rate(1104,1104)
    def test_byte_order(self):self.assertEqual(c.packed([1,256]),bytes([1,0,0,0,0,1,0,0]))
    def test_slot_bounds(self):
        for n in range(1,25):
            v=[sum(k for k in (j,n-j) if k>=2) for j in range(n+1)];b=c.rotation_bounds([n]);self.assertEqual((b['minimum_movable'],b['maximum_movable']),(min(v),max(v)))
    def test_shift_fraction(self):self.assertTrue(c.variation(52968,42375,.03001));self.assertFalse(c.variation(52968,42374,.1));self.assertFalse(c.variation(52968,52968,.03))
    def test_no_freeze_on_prefix(self):self.assertEqual(c.prefix(c.names()[:3],c.names()[:3]),3)
    def test_partial(self):
        with self.assertRaisesRegex(ValueError,'prefix'):c.prefix([],[],True)
    def test_out_of_order(self):
        with self.assertRaisesRegex(ValueError,'prefix'):c.prefix(c.names()[1:2],c.names()[1:2])
    def test_stray(self):
        with self.assertRaisesRegex(ValueError,'prefix'):c.prefix([],['stray'])
    def test_cap(self):self.assertEqual(c.ledger([6,90,84]),dict(charged=180,closed=True,interrupted=False))
    def test_full_debit(self):self.assertEqual(c.ledger([6,88,None]),dict(charged=180,closed=False,interrupted=True))
    def test_overdue(self):
        with self.assertRaisesRegex(ValueError,'overrun'):c.ledger([8,88,85])
    def test_no_reset(self):
        with self.assertRaisesRegex(ValueError,'guard'):c.ledger([1,None,3])
    def test_short_tail(self):
        with self.assertRaisesRegex(ValueError,'guard'):c.ledger([87,90,1])
    def test_budgets(self):self.assertEqual([c.space(initial=True),c.space(),c.space(29),c.space(30)],[1458500000,1450500000,1059000000,1045500000])
    def test_floor_boundary(self):self.assertFalse(c.disk(c.space()-1)['enough_for_students']);self.assertTrue(c.disk(c.space())['enough_for_students']);self.assertFalse(c.disk(c.space())['enough_for_staging'])
    def test_no_negative_budget(self):
        with self.assertRaisesRegex(ValueError,'terminal count'):c.space(31)
    def test_timing_guard(self):
        z=dict(seconds=[.2]*64,widths=[32]*64,projected_s=.2*1188,peak_mib=300,state_bytes=12000000);self.assertFalse(c.timing(z)['passes'])
    def test_two_votes(self):self.assertEqual(c.paired_rate(3,4),.375)
    def test_large_rate(self):
        with self.assertRaisesRegex(ValueError,'denominator'):c.paired_rate(11,5)

class Decision(unittest.TestCase):
    def setUp(self):self.z={k:dict(net=121,by_start=[61,60],by_block=[30,30,30,31,0],ce_change=0.) for k in ['rotated','uniform']}
    def test_boundary(self):self.assertTrue(c.advancement(self.z))
    def test_low_one(self):self.z['uniform'].update(net=120,by_start=[60,60],by_block=[30,30,30,30,0]);self.assertFalse(c.advancement(self.z))
    def test_one_seed(self):self.z['rotated']['by_start']=[0,121];self.assertFalse(c.advancement(self.z))
    def test_three_blocks(self):self.z['rotated']['by_block']=[41,40,40,0,0];self.assertFalse(c.advancement(self.z))
    def test_loss(self):self.z['uniform']['ce_change']=1.e-10;self.assertFalse(c.advancement(self.z))
    def test_contradiction(self):
        self.z['rotated']['net']=122
        with self.assertRaisesRegex(ValueError,'sums'):c.advancement(self.z)
