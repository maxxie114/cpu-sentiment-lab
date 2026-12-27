"""Synthetic slot/ordinal distinctions; no original inputs or scores."""
import unittest
import build_rosters as b
import contracts as c

class LocalGlobal(unittest.TestCase):
    def setUp(self):
        self.parts=[[0,2,4],[1,3],[5],[6,8],[7],[9],[10,11],[12],[13,14]];self.fit=[i for i in range(15) if i not in (0,2,4)]
    def test_local(self):
        f,info=b.independent(self.parts,self.fit);self.assertEqual((info['distinct_components'],info['largest'],info['singletons']),(8,2,4));self.assertEqual(f[0],f[1]);self.assertEqual(set(f),set(range(5)))
    def test_reverse(self):self.assertEqual(b.independent(self.parts,self.fit),b.independent([t[::-1] for t in self.parts[::-1]],self.fit))
    def test_cuts(self):
        with self.assertRaisesRegex(ValueError,'cut component'):b.independent(self.parts,self.fit[1:])
    def test_duplicates(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):b.independent(self.parts,self.fit+[1])
    def test_missing(self):
        with self.assertRaisesRegex(ValueError,'coverage'):b.independent(self.parts[:-1],self.fit)
    def test_receipt(self):
        f,_=b.independent(self.parts,self.fit);hold=[i for i,t in enumerate(f) if t==0];learn=[i for i,t in enumerate(f) if t!=0];z=dict(fold=0,query=len(hold),fit=len(learn),fit_hash=c.tag(learn),query_hash=c.tag(hold));x=b.membership(self.fit,f,0,z);self.assertNotEqual(x['query_hash'],x['global_query']);z['query_hash']=x['global_query']
        with self.assertRaisesRegex(ValueError,'local order'):b.membership(self.fit,f,0,z)
