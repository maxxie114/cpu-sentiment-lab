"""Synthetic state/target mutations. Default suite needs NumPy but no training data."""
import math,copy,unittest,sys,io,contextlib
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
import numpy as np
import contracts as c,guard as g,runtime as rt,students as students,execute
from guard import check

class Slots(unittest.TestCase):
    def setUp(self):
        self.ctx={i:dict(query=[i],ids=[j for j in range(5) if j!=i],meta=dict(block=i,query=c.tag([i]),fit=c.tag([j for j in range(5) if j!=i]))) for i in range(5)};self.groups=list(range(5))
    def test_five_blocks(self):rt.verify_context(self.ctx,self.groups,5)
    def test_group_across_blocks(self):
        with self.assertRaisesRegex(ValueError,'group split'):rt.verify_context(self.ctx,[0,0,1,2,3],5)
    def test_duplicate_ordinal(self):
        self.ctx[4]['query']=[0]
        with self.assertRaisesRegex(ValueError,'identity'):rt.verify_context(self.ctx,self.groups,5)
    def test_remapped_slot(self):
        self.ctx[3]['ids'].reverse()
        with self.assertRaisesRegex(ValueError,'identity'):rt.verify_context(self.ctx,self.groups,5)
    def test_unexpected_fold(self):
        self.ctx[5]=self.ctx[0]
        with self.assertRaisesRegex(ValueError,'five'):rt.verify_context(self.ctx,self.groups,5)
    def test_labels_not_in_fold(self):
        with self.assertRaisesRegex(ValueError,'ordered'):rt.block_context(None,[],[],5,[1,2],[2],[],{},3)
    def test_actual_block(self):
        t={'meta':{'block':0}};name='4-607-aligned'
        with self.assertRaisesRegex(ValueError,'block'):students.arm_key(t,name,'x','y',{})
    def test_reference_phase_identity(self):
        r={'meta':{'block':4,'schedules':{'607':{'epoch_digests':['x']*4}}},'seal':{'digests':{'aligned':'a','rotated':'b'}}};arr=[students.arm_key(r,'4-607-'+m,'q','r',{'607':'seed'}) for m in c.MODES];self.assertEqual(len(set(arr)),3)
    def test_parent_arguments(self):
        # Keep the historical PR64/PR66 schema-order regression covered.
        import ast
        x=ast.parse(Path(rt.__file__).read_text());links=[z for z in ast.walk(x) if isinstance(z,ast.Call) and isinstance(z.func,ast.Attribute) and z.func.attr=='parents'];self.assertEqual(len(links),1);self.assertTrue(links[0].keywords and not links[0].args)
    def test_arm_instances(self):
        self.assertEqual([len([n for n in c.names() if n.startswith(str(k)+'-')]) for k in c.FOLDS],[6]*5)
    def test_historical_timing(self):
        self.assertEqual((c.blueprint()['stops'],c.blueprint()['terminal']),([276,552,828,1104],1104))
    def test_treatment_streams_bound(self):
        r={'meta':{'block':1,'schedules':{'601':{'epoch_digests':['x']*4}}},'seal':{'digests':{'aligned':'a'}}};a=students.arm_key(r,'1-601-aligned','run','targets',{'601':'seed'});r['seal']['digests']['aligned']='other';b=students.arm_key(r,'1-601-aligned','run','targets',{'601':'seed'});self.assertNotEqual(a,b)

class Strata(unittest.TestCase):
    def setUp(self):
        t=self.t=dict(ids=[0,1,2,3],y=[1,1,0,0],inner=np.array([0,0,1,1]),order=np.array([1,0,3,2]),roles=[True,True,False,False],lens=[3]*4,x=[[101,k,102] for k in range(104,108)])
        t['meta']=dict(fit=c.tag(t['ids']),reference_digest=c.tag(t['y']),content_digest=c.digest([v[1:-1] for v in t['x']]),roles=c.tag(t['roles']),lengths=c.tag(t['lens']),inner={'assignment':c.tag(t['inner'])},rotation={'rotation':c.tag(t['order'])},n=4)
    def test_acceptable(self):rt.check_teacher_inputs(self.t)
    def test_label_preservation(self):
        self.t['y'][0]=0;self.t['meta']['reference_digest']=c.tag(self.t['y'])
        with self.assertRaisesRegex(ValueError,'stratum'):rt.check_teacher_inputs(self.t)
    def test_mixed_inner(self):
        self.t['inner'][1]=1;self.t['meta']['inner']['assignment']=c.tag(self.t['inner'])
        with self.assertRaisesRegex(ValueError,'stratum'):rt.check_teacher_inputs(self.t)
    def test_permutation(self):
        self.t['order'][1]=1;self.t['meta']['rotation']['rotation']=c.tag(self.t['order'])
        with self.assertRaisesRegex(ValueError,'slots'):rt.check_teacher_inputs(self.t)
    def test_special(self):
        self.t['x'][0][0]=0
        with self.assertRaisesRegex(ValueError,'special'):rt.check_teacher_inputs(self.t)
    def test_content(self):
        self.t['x'][0][1]+=1
        with self.assertRaisesRegex(ValueError,'fit changed'):rt.check_teacher_inputs(self.t)
    def test_roles(self):
        self.t['roles'][0]=False;self.t['meta']['roles']=c.tag(self.t['roles'])
        with self.assertRaisesRegex(ValueError,'stratum'):rt.check_teacher_inputs(self.t)
    def test_required_shift(self):self.assertTrue(c.variation(52968,42375,.031));self.assertFalse(c.variation(52968,42374,.031));self.assertFalse(c.variation(52968,52968,.03))
    def test_same_stream(self):
        name=c.names()[0];row={'done':{'target':'x'},'terminal':{'trace':'a','rng':'b'},'midpoint':{'trace':'m','rng':'r'}};t={name:row};refs={};students.compare_stream(t,refs,name,['a']);t[c.names()[1]]=copy.deepcopy(row)
        with self.assertRaisesRegex(ValueError,'supervision'):students.compare_stream(t,refs,c.names()[1],['a'])
    def test_changed_trace(self):
        with self.assertRaisesRegex(ValueError,'triplet trace'):students.compare_stream({},{(0,601):['b']},c.names()[0],['a'])

# Called only by the synthetic harness on a fresh toy run. Fault injection never changes disk evidence.
def exercise_failures(engine,root,ctx,run_key,targets,records,held,groups):
    names=c.names();first=names[0];folder=root/'arms'/first;record=records[first];clock=folder/'clock';base_reader=g.read;failures=[]
    def expect(label,why,fn):
        try:fn()
        except (ValueError,FileExistsError,BlockingIOError) as err:
            if why and why not in str(err):raise
            failures.append(label)
        else:raise ValueError('unrejected fixture: '+label)
    def mutate(path,*args):
        t=base_reader(path,*args)
        if path.name=='0001.closed':t['elapsed']=91.
        return t
    with patch.object(g,'read',side_effect=mutate):expect('overdue reservation','overrun',lambda:g.clocks(clock,record['done']['binding']))
    def inspect():return students.inspect(engine,folder,ctx[0],first,run_key,targets)
    for key,field,reason in [('record.json','payload','terminal identity'),('midpoint.json','rng','midpoint identity'),('done.json','ledger','completion record')]:
        def bad(path,*args):
            t=base_reader(path,*args)
            if path.name==key:t[field]='0'*64
            return t
        with patch.object(students,'read',side_effect=bad):expect('altered '+field,reason,inspect)
    def invalid_opt(value,opt,step,lr):return original(value,opt,step+1,lr)
    original=engine.st.engine.validate_optimizer
    with patch.object(engine.st.engine,'validate_optimizer',side_effect=invalid_opt):expect('wrong optimizer step','optimizer step',inspect)
    with patch.object(students,'replay_trace',wraps=students.replay_trace) as guard:
        inspect();check(guard.call_count==1,'missing trace replay')
    expect('repeated training','no arm replay',lambda:students.train(engine,folder,ctx[0],first,run_key,targets,None))
    expect('early freeze','joint panel',lambda:students.seal(root,dict(list(records.items())[:29]),run_key,targets,True))
    expect('unverified backup','recovery receipts',lambda:students.seal(root,records,run_key,targets,True))
    step=folder/f"step-{record['terminal']['step']:04d}"/'state.pt';dest=root/'witnesses'/(first+'.json')
    with step.open('rb') as f:expect('same-inode backup','same inode',lambda:g.receipt(dest,root,first,record,f,c.digest('return')))
    with (root/'protocol.json').open('rb') as f:expect('wrong backup bytes','returned copy',lambda:g.receipt(dest,root,first,record,f,c.digest('return')))
    with g.writer(root,False):
        def second_writer():
            with g.writer(root,False):raise RuntimeError('duplicate writer entered')
        expect('concurrent writer',None,second_writer)
    expect('outcome before seal','inventory',lambda:execute.score(engine,root,{},held,groups,lambda n:None))
    check(not dest.exists() and not (root/'scores').exists() and not (root/'freeze.json').exists(),'failed guard wrote evidence');return failures
