import itertools,math,unittest
import verify_interaction_results as v
from cue_counts import table,NAMES
class Public(unittest.TestCase):
    def setUp(self):
        read=lambda n:v.r(v.BASE/(n+'.json'));self.a=read('audit');self.q=read('report');self.s=read('protocol');self.x=read('execution');self.c=read('cues')['groups'];self.k='true_minus_null'
    def test_all(self):v.verify()
    def test_arm(self):
        x=self.x['557-null'];self.assertEqual(len(v.arm('557-null',self.s,x,x['done'])),5)
    def test_ledger(self):
        x=self.x['557-true'];x['clock']['0002.open']['prior']+=.5
        with self.assertRaisesRegex(ValueError,'carry'):v.arm('557-true',self.s,x,x['done'])
    def test_chain(self):
        x=self.x['563-null'];x['records'][2]['payload']='0'*64
        with self.assertRaisesRegex(ValueError,'chain'):v.arm('563-null',self.s,x,x['done'])
    def test_missing_close(self):
        x=self.x['563-true'];del x['clock']['0002.closed']
        with self.assertRaises(ValueError):v.arm('563-true',self.s,x,x['done'])
    def test_interaction(self):
        self.q['diagnostic']['parent']['student']['but']['mean']+=.1
        with self.assertRaisesRegex(ValueError,'interaction'):v.diagnostics(self.q,self.a)
    def test_confused_teacher(self):
        self.q['diagnostic']['557-true']['teacher']['but_reversals']-=1
        with self.assertRaisesRegex(ValueError,'teacher'):v.diagnostics(self.q,self.a)
    def test_bad_net(self):
        self.q['contrasts'][self.k]['pairs'][0]['lost']+=1
        with self.assertRaises(ValueError):v.contrast(self.k,self.q,self.a,self.c)
    def test_bad_sd(self):
        self.q['contrasts'][self.k]['sample_sd']+=.0003
        with self.assertRaises(ValueError):v.contrast(self.k,self.q,self.a,self.c)
    def test_bad_pattern(self):
        self.a['patterns'][self.k]={'A0':872}
        with self.assertRaises(ValueError):v.contrast(self.k,self.q,self.a,self.c)
    def test_bad_slice(self):
        self.c['either']['correct']['557-true']-=1
        with self.assertRaises(ValueError):v.contrast(self.k,self.q,self.a,self.c)
    def test_tiny_law(self):
        hist={'++':1,'+-':2,'-0':1};z=sorted(sum(x)/8 for x in itertools.product([2,0,0,-1],repeat=4));self.assertEqual(v.quantiles(hist),[z[math.ceil(len(z)*p)-1] for p in (.025,.975)])
        self.assertEqual(v.quantiles({'00':10}),[0,0])
    def test_both_connectives(self):
        seq=[[101,i,102] for i in [2021,2348,106]];p={k:[0,1,0] for k in NAMES};x=table(seq,[0,1,1],p);self.assertEqual(x['either']['n'],2);self.assertEqual(x['neither']['correct']['parent'],0)
    def test_bad_integer(self):
        with self.assertRaises(ValueError):table([[101,2021,102],[101,117,102]],[0,0],{k:[False,1] for k in NAMES})
