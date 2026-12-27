import unittest,math
import sharing as s

class Fixture(unittest.TestCase):
    def test_start_end(self):self.assertEqual(set(s.grams('cat')),{'<ca','cat','at>'});self.assertEqual(s.grams('cat'),s.grams('##cat'))
    def test_unique(self):self.assertEqual(len(s.grams('aaaaa')),3)
    def test_nonletters(self):
        for x in ['','##','hi','Cat','éclat','##a1b','ht-ps','###cat']:self.assertEqual(s.grams(x),())
    def test_roles(self):
        v=['ignore']*104+['aba','bat','##aba','##tab','##xyz','coal','aaaaa','aaaaa1','abcde'];b,p,g,n=s.mapping(v);self.assertEqual(p[:104],list(range(104)));self.assertEqual(p[104:106],[105,104]);self.assertEqual(set(p[106:109]),{106,107,108});self.assertTrue(all(p[i]!=i for i in range(106,109)));self.assertEqual(p[-4:],[109,110,111,112]);self.assertEqual(n,3)
    def test_sparse_group(self):
        b,p,g,n=s.mapping(['']*104+['aaaaa','catty','charm','bbbbb']);self.assertEqual(p[-4:],[107,106,105,104]);self.assertEqual(g,2)
    def test_gate(self):
        folders=[dict(real={'correct':2},rotated={'correct':1}) for _ in range(4)]+[dict(real={'correct':2},rotated={'correct':2})];a=dict(real=dict(correct=71,mse=.1),rotated=dict(correct=40,mse=.2));base=dict(correct=40,mse=.21);self.assertTrue(all(s.gate(a,base,folders).values()));a['real']['correct']=70;self.assertFalse(s.gate(a,base,folders)['vs_counts']);a['real']['mse']=.2;self.assertFalse(s.gate(a,base,folders)['mse_both']);self.assertFalse(s.gate(a,base,folders[1:])['four_folds'])
