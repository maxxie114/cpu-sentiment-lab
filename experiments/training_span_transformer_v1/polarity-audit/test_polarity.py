import unittest,math
from collections import defaultdict
import polarity as p

PAIR=((0,1,.18,.75),(1,0,.70,.40))
class Rules(unittest.TestCase):
    def test_all_edges(self):
        words={(1,2,3,4):0,(3,4,5,6):1,(1,2,3):0,(4,3,2,1):0,(1,2,4,5):1};q=(1,2,3,4,5,6);t=p.make_trie(words);a=p.via_slices(q,words)
        self.assertEqual(a,{(1,2,3,4),(3,4,5,6)});self.assertEqual(a,p.via_trie(q,t));self.assertEqual(p.via_trie((1,2,3),t),set())
    def test_only_exchanged(self):
        w=(1,2,3,4,5);u=w[:-1];tags=p.choose({w,u},{u});self.assertEqual(tags,(frozenset([u]),u));self.assertEqual(tags,p.backward(w,{u}));self.assertEqual(p.choose({w,u},set()),(frozenset(),None))
    def test_duplicate_positions(self):
        q=(1,2,3,4)*2;t=q[:4];hits=p.via_slices(q,{t});self.assertEqual(len(hits),1);self.assertEqual(p.choose(hits,{t}),p.backward(q,{t}))
    def test_match_pools(self):
        w={(k,)*4:k%2 for k in range(8)};u=(1,)*5;w[u]=0;exp={(1,)*4,(3,)*4,(2,)*4,u};a,b=p.exchange(w,exp);self.assertEqual((a,b),p.exchange_again(w,exp));self.assertNotIn(u,a);self.assertTrue(a<=exp and not b&exp);self.assertEqual(len(a),3)
    def test_tie_and_order(self):
        q=(1,2,3,4,5);x=q[:-1];y=q[1:];a={x,y};tied,one=p.choose(a,a);self.assertEqual((tied,one),p.backward(q,a));self.assertEqual(len(tied),2);self.assertIn(one,tied)
        self.assertEqual(p.groups({0,1},1,1),('mixed','same'));self.assertEqual(p.groups({0,1},1,0),('mixed','opposite'))
    def test_defined_labels(self):
        self.assertEqual(p.groups(set(),None,1),('none','none'));self.assertEqual(p.groups({0},0,1),('opposite','opposite'));self.assertEqual(p.groups({1},1,1),('same','same'))
        with self.assertRaises(ValueError):p.groups({0},1,0)
    def test_boundaries(self):self.assertEqual([p.band(i,10) for i in (0,4,5,8,9,10)],['none','below_half','half_to_90','half_to_90','at_least_90','at_least_90'])
    def test_folds(self):self.assertEqual(p.fold([1,2,3,2]),p.fold([2,3,1,2]))
    def test_tie_break_argmax(self):
        z=dict(logits=[[0.,0.],[0.,1000.]],predictions=[0,1],n=2,correct=2,cross_entropy=math.log(2)/2);self.assertEqual(p.response(z,[0,1]),[(0,.5),(1,1.)])
        z['predictions'][0]=1
        with self.assertRaisesRegex(ValueError,'argmax'):p.response(z,[0,1])
    def test_nonfinite(self):
        with self.assertRaisesRegex(ValueError,'logits'):p.response(dict(n=1,logits=[[math.nan,1.]],predictions=[1]),[1])
    def test_integer_only(self):
        with self.assertRaisesRegex(ValueError,'binary'):p.response(dict(n=1,logits=[[0.,1.]],predictions=[True]),[1])
    def test_compatibility(self):
        with self.assertRaisesRegex(ValueError,'earlier'):p.response(dict(n=1,logits=[[0.,1.]],predictions=[1],correct=1,cross_entropy=.5),[1])
    def test_complement(self):
        v=(((0,.2),(1,.8)),((1,.9),(1,.8)));x=p.joint(1,v);y=p.joint(0,v);self.assertEqual(p.flip(x),y)
    def test_pair_sign(self):
        z=p.pooled(p.cell([PAIR]*30));self.assertEqual((z['fixed'],z['lost'],z['decisions']),(30,30,60));self.assertEqual(z['effect'],0);self.assertAlmostEqual(z['score_delta'],.135)
    def test_both_suppressed(self):
        z=defaultdict(list,same=[PAIR]*29,opposite=[PAIR]*80);self.assertIsNone(p.binary_table(z));z['same'].append(PAIR);self.assertEqual(len(p.binary_table(z)),2)
    def test_small_mixed(self):
        z=defaultdict(list,same=[PAIR]*531,opposite=[PAIR]*455,mixed=[PAIR]);s=p.strict_table(z);self.assertEqual(s['mode'],'coarsened');self.assertNotIn('mixed',s['groups']);self.assertNotIn('roots',s['groups']['same']);self.assertEqual(s['groups']['same']['roots_nearest_100'],500)
    def test_empty_mixed(self):
        z=defaultdict(list,same=[PAIR]*31,opposite=[PAIR]*35);s=p.strict_table(z);self.assertEqual(s['mode'],'complete');self.assertEqual(set(s['groups']),{'same','opposite'})
    def test_weighting(self):
        a=((1,0,1.,0.),)*2;b=p.flip(a);z={'A':p.binary_table(dict(same=[a]*30,opposite=[b]*40)),'B':None};self.assertIsNone(p.standard(z))
        z['C']=p.binary_table(dict(same=[b]*100,opposite=[a]*40));s=p.standard(z);self.assertEqual(s['roots'],210);self.assertAlmostEqual(s['effects']['same']['effect'],1/3);self.assertAlmostEqual(s['effects']['opposite']['score_delta'],-1/3)
