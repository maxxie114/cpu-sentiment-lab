"""Public receipt mutation tests. None requires the training corpus."""
import unittest,copy,math
from pathlib import Path
import verify_preflight as v

class Receipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.receipt=v.load(v.ROOT/'preflight.json',v.SEAL)
    def setUp(self):
        self.r=copy.deepcopy(self.receipt);self.b=self.r['blocks']['0'];self.z=self.b['inner'];self.s=self.b['streams']['601'];self.x=self.r['configuration']
    def reject(self,why):
        with self.assertRaisesRegex(ValueError,why):v.validate(self.r)
    def test_clean(self):self.assertFalse(v.run()['training_authorized_by_preflight'])
    def test_partial_refs(self):
        with self.assertRaisesRegex(ValueError,'parent folders'):v.run(pilot=Path('unused'))
    def test_nonzero_runs(self):self.r['teacher_fits']=1;self.reject('no execution')
    def test_promote(self):self.r['training_authorized_by_preflight']=True;self.reject('no execution')
    def test_source(self):self.r['parents']['pilot']='other';self.reject('seals')
    def test_pristine(self):self.r['runtime']['live_tensor_initialization']=True;self.reject('runtime limits')
    def test_seed_mismatch(self):self.r['runtime']['pristine_reference_count']=1;self.reject('runtime limits')
    def test_no_fold_zero(self):del self.r['blocks']['0'];self.reject('five blocks')
    def test_wrong_panel(self):self.x['arms']=24;self.reject('plan constants')
    def test_gate_inherited(self):self.x['analysis']['net_min']=98;self.reject('plan constants')
    def test_old_fold_gate(self):self.x['analysis']['positive_blocks']=3;self.reject('plan constants')
    def test_order_mismatch(self):self.b['slot_hash']='a'*64;self.reject('slot order')
    def test_bad_outer(self):self.b['outer']['fit']+=1;self.reject('outer rows')
    def test_missing_receiver(self):self.z['folds'][0]['query']-=1;self.reject('inner complement')
    def test_wrong_number(self):self.z['sizes'][2]-=1;self.reject('inner sizes')
    def test_cut_group(self):self.b['split_inner_components']=1;self.reject('separation')
    def test_contact(self):self.b['shared_with_outer']=1;self.reject('separation')
    def test_teacher_edge(self):self.b['crossing_inner_edges']=1;self.reject('separation')
    def test_repeated_ordinal_tag(self):self.z['folds'][0]['global_fit']=self.z['folds'][0]['fit_hash'];self.reject('coordinate systems')
    def test_assignment_corruption(self):self.z['distinct_components']+=1;self.reject('components')
    def test_lost_inner_root(self):self.z['folds'][2]['fit_roots']-=1;self.reject('root counts')
    def test_double_counted_edge(self):self.z['contained_pairs']+=1;self.reject('four appearances')
    def test_implicit_rootless_addback(self):self.b['outer']['rootless_withheld']=0;self.reject('outer coverage')
    def test_false_movable(self):self.b['rotation_bounds']['minimum_movable']+=1;self.reject('rotation bounds')
    def test_missing_pass(self):self.s.pop();self.reject('passes')
    def test_short_batch_last_pass(self):self.s[3]['short_step']=828;self.reject('batch shapes')
    def test_epoch_reused(self):self.s[3]['passes']=self.s[0]['passes'];self.reject('unique commitments')
    def test_hardcoded_fold(self):self.r['blocks']['2']['streams']['601'][0]['dropout']=self.s[0]['dropout'];self.reject('RNG schedule')
    def test_storage(self):self.r['storage']['reserve']-=1;self.reject('storage guard')
    def test_future_recovery_budget(self):self.r['storage']['enough_for_students']=True;self.reject('storage guard')
    def test_no_staging(self):self.r['storage']['staging']=0;self.reject('storage guard')
    def test_memory(self):self.r['memory']['limit']=2**33;self.reject('memory')
    def test_projected(self):self.r['timing']['scaled_s']=0.;self.reject('timing scaling')
    def test_timing_memory(self):self.r['timing']['reference_peak_mib']=1200;self.reject('timing guard')
    def test_workload(self):
        t=v.summary(self.r);self.assertEqual(t['teacher_fit_rows'],4*t['teacher_queries']);self.assertTrue(t['margin_4k_bytes']<8_000_000);self.assertAlmostEqual(t['padding_share'],1-t['positions']/t['padded'])
