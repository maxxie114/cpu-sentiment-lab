"""Budget, transaction and integrity negatives; no output folders created."""
import argparse,contextlib,io,sys,json,math,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import contracts as c,guard as g,execute as e,students as s

class Budget(unittest.TestCase):
    def test_initial(self):self.assertEqual(g.admission(1458500000,initial=True),1458500000)
    def test_short_one(self):
        with self.assertRaisesRegex(ValueError,'storage'):g.admission(1458499999,initial=True)
    def test_after_teachers(self):self.assertEqual(g.admission(1450500000),1450500000)
    def test_require_buffer(self):
        with self.assertRaisesRegex(ValueError,'storage'):g.admission(1045499999,30)
    def test_stage_no_credit(self):
        with self.assertRaisesRegex(ValueError,'terminal count'):g.admission(2000000000,1,True)
    def test_per_terminal(self):self.assertEqual(c.space(10)-c.space(11),13500000)
    def test_no_negative(self):
        with self.assertRaisesRegex(ValueError,'terminal count'):g.admission(2000000000,-1)
    def test_missing_close_debits_full(self):self.assertEqual(c.ledger([20.,80.,None]),dict(charged=180.,closed=False,interrupted=True))
    def test_invalid_resume(self):
        with self.assertRaisesRegex(ValueError,'guard'):c.ledger([None,0.])
    def test_overrun(self):
        with self.assertRaisesRegex(ValueError,'overrun'):c.ledger([4.,89.,88.])
    def test_full_cap(self):self.assertEqual(c.ledger([4.,89.,87.])['charged'],180.)
    def test_nan(self):
        with self.assertRaisesRegex(ValueError,'overrun'):c.ledger([float('nan')])
    def test_no_credit_stray(self):
        with self.assertRaisesRegex(ValueError,'prefix'):c.prefix([],['0-601-aligned'])
    def test_credit_order(self):
        with self.assertRaisesRegex(ValueError,'prefix'):c.prefix(c.names()[1:3],c.names()[1:3])
    def test_recovered(self):self.assertEqual(c.prefix(c.names()[:11],list(reversed(c.names()[:11]))),11)
    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,'prefix'):c.prefix(c.names()[:1],c.names()[:1]*2)
    def test_protected_overlap(self):
        with self.assertRaisesRegex(ValueError,'overlap'):g.protect(g.ROOT/'results',[g.ROOT])
    def test_readonly_admit(self):
        dest=g.ROOT.parent/'nonexistent-check-only-000';args=e.inputs_parser().parse_args(['admit','--out',str(dest)]);buffer=io.StringIO()
        with patch('execute.shutil.disk_usage',return_value=NS(free=1458499999)),contextlib.redirect_stdout(buffer):self.assertEqual(e.execute(args),3)
        self.assertEqual(json.loads(buffer.getvalue())['initial_shortfall'],1)
    def test_fail_before_writer(self):
        # Test double for preconditions only: a production-path no-go can never reach a writer.
        a=NS(stage='lock',out=g.ROOT.parent/'new-run-refusal',package=None,package_sha=None,pin=None)
        with patch.object(e,'validate_args'),patch.object(g,'package'),patch.object(g.shutil,'disk_usage',return_value=NS(free=1450500000)),patch.object(g,'writer') as writer:
            with self.assertRaisesRegex(ValueError,'storage'):e.execute(a)
            writer.assert_not_called()

class States(unittest.TestCase):
    def test_syntax(self):
        self.assertEqual(len(c.names()),30)
        for name in c.names():self.assertEqual('-'.join(map(str,s.split(name))),name)
    def test_unsupported_arm(self):
        with self.assertRaisesRegex(ValueError,'unplanned'):s.split('0-607-teacher')
    def test_old_treatment(self):
        with self.assertRaisesRegex(ValueError,'unplanned'):s.split('4-601-matched_block')
    def test_no_subset(self):
        with self.assertRaisesRegex(ValueError,'joint panel'):s.seal(None,dict.fromkeys(c.names()[:-1]),'r','t',True)
    def test_same_model(self):
        with self.assertRaisesRegex(ValueError,'joint panel'):s.seal(None,{n:{'done':{'model':'same'}} for n in c.names()},'r','t',True)
    def test_hash_short(self):
        with self.assertRaisesRegex(ValueError,'length limit'):g.stream(io.BytesIO(b'abcd'),3)
    def test_hash_exact(self):self.assertEqual(g.stream(io.BytesIO(b'abcd'),4),(4,g.hx(b'abcd')))
    def test_no_filename_credit(self):
        with patch.object(g,'prefix',side_effect=ValueError('partial')),patch.object(s,'train') as train:
            with self.assertRaisesRegex(ValueError,'partial'):s.queue(None,g.ROOT,{},'r','t',30,lambda n:None)
            train.assert_not_called()
    def test_invalid_restore_before_credit(self):
        calls=[];name=c.names()[0]
        with patch.object(g,'prefix',return_value=[name]),patch.object(s,'inspect',side_effect=ValueError('corrupt payload')):
            with self.assertRaisesRegex(ValueError,'corrupt'):s.queue(None,g.ROOT,{0:None},'r','t',1,calls.append)
        self.assertEqual(calls,[])
    def test_no_witness_skip(self):
        records={n:{'done':{'model':n}} for n in c.names()}
        with patch.object(g,'witnesses',side_effect=ValueError('unwitnessed')):
            with self.assertRaisesRegex(ValueError,'unwitnessed'):s.seal(g.ROOT,records,'r','t',True)
    def test_run_path_guard(self):
        with self.assertRaisesRegex(ValueError,'canonical'):g.protect(Path('relative'),[])
    def test_cache_only_audit(self):
        import ast
        a=ast.parse((g.ROOT/'execute.py').read_text());f=next(v for v in a.body if isinstance(v,ast.FunctionDef) and v.name=='audit');self.assertFalse(any(isinstance(x,ast.Attribute) and x.attr in ('predict','forward','step','train','score','construct') for x in ast.walk(f)))
    def test_incomplete_targets(self):
        args=e.inputs_parser().parse_args(['fit','--out',str(g.ROOT.parent/'unused'),'--limit','1'])
        with self.assertRaisesRegex(ValueError,'pinned inputs'):e.validate_args(args)
    def test_duplicate_score_refused(self):
        with patch.object(g,'clean_tree'),patch.object(g,'exact',side_effect=ValueError('inventory')),patch.object(g,'create') as create:
            with self.assertRaisesRegex(ValueError,'inventory'):e.score(None,g.ROOT,{},None,None,None)
            create.assert_not_called()

class Evidence(unittest.TestCase):
    def setUp(self):
        import verify_adapter as v
        self.v=v;self.z=g.read(g.ROOT/'synthetic.json');self.r=g.read(g.ROOT/'admission.json')
    def test_snapshot(self):self.v.validate_snapshot(self.r)
    def test_projected_space(self):
        self.r['free']+=434110464
        with self.assertRaisesRegex(ValueError,'admission'):self.v.validate_snapshot(self.r)
    def test_forecast_not_authority(self):
        self.r['enough_for_staging']=True
        with self.assertRaisesRegex(ValueError,'admission'):self.v.validate_snapshot(self.r)
    def test_synthetic(self):self.v.validate_synthetic(self.z)
    def test_bad_quantity(self):
        self.z['toy']['students']=24
        with self.assertRaisesRegex(ValueError,'coverage'):self.v.validate_synthetic(self.z)
    def test_missing_copy(self):
        self.z['toy']['verified_copies']=29
        with self.assertRaisesRegex(ValueError,'coverage'):self.v.validate_synthetic(self.z)
    def test_incomplete_draws(self):
        self.z['evaluation_shape']['paired_draws']=5000
        with self.assertRaisesRegex(ValueError,'full-size'):self.v.validate_synthetic(self.z)
    def test_false_real_result(self):
        self.z['toy']['real_fits']=1
        with self.assertRaisesRegex(ValueError,'boundary'):self.v.validate_synthetic(self.z)
    def test_wrong_fixture(self):
        self.z['toy']['architecture']['width']=64
        with self.assertRaisesRegex(ValueError,'fixture'):self.v.validate_synthetic(self.z)
    def test_duplicate_fault(self):
        f=self.z['toy']['rejected_faults'];f[0]=f[-1]
        with self.assertRaisesRegex(ValueError,'fault'):self.v.validate_synthetic(self.z)
    def test_disjoint_evaluation(self):
        self.z['evaluation_shape']['draw_totals_agree']=False
        with self.assertRaisesRegex(ValueError,'full-size'):self.v.validate_synthetic(self.z)
    def test_parent_subset(self):
        with self.assertRaisesRegex(ValueError,'parent folders'):self.v.run(pilot=Path('omitted'))
