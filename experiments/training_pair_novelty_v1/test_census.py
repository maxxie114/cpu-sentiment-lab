import unittest
from fractions import Fraction
import numpy as np
import cohorts as c

class Data(unittest.TestCase):
    def test_no_cross_boundary(self):
        w,p,d=c.dictionaries([(104,105),(106,107),(108,)])
        self.assertNotIn((105,106),p);self.assertEqual(len(d),7);self.assertEqual(len(w),5)
    def test_repetition(self):
        w,p,d=c.dictionaries([(104,105)])
        v,u,e=c.stats_for_queries([(105,104,105,104)],w,p,d)
        self.assertEqual(v,[(4,0,2,Fraction(2,3))]);self.assertEqual((u,e),(1,0))
    def test_unseen_token(self):
        w,p,d=c.dictionaries([(104,105)])
        v,u,e=c.stats_for_queries([(108,108)],w,p,d);self.assertEqual((v[0][:3],u,e),((2,2,1),2,1))
    def test_one_piece(self):
        w,p,d=c.dictionaries([(104,105)])
        v,u,e=c.stats_for_queries([(104,)],w,p,d);self.assertEqual(v[0],(1,0,0,0))
    def test_order(self):
        w,p,d=c.dictionaries([(104,105)])
        self.assertEqual(c.stats_for_queries([(105,104)],w,p,d)[0][0][3],1)
    def test_tamper(self):
        w,p,d=c.dictionaries([(104,105)])
        with self.assertRaisesRegex(ValueError,'position'):c.stats_for_queries([(104,105)],w,p,d[:-1])
    def test_purge_floor(self):
        a=(104,105,106,107,108);self.assertEqual(c.purge([a],[a[:3],a[:4],a[1:],a[::-1]]),{1,2})
    def test_strict_balance(self):
        q=[(104,105),(114,115),(116,117),(140,141),(108,109,110),(112,)];x=[(2,0,1,Fraction(1)),(2,1,1,Fraction(1)),(2,0,0,Fraction(0)),(2,0,0,Fraction(0)),(3,0,1,Fraction(1,2)),(1,0,0,Fraction(0))]
        g,_=c.group('1',list(range(6)),q,x);self.assertEqual(g['full']['higher'],[0,1,4]);self.assertEqual(g['balanced']['higher'],[0]);self.assertEqual(len(g['balanced']['lower']),1)
    def test_tied_boundary(self):
        q=[(104,i) for i in range(110,117)];rows=[(2,0,1,Fraction(1))]*7
        for j,n in [('1',4),('2',3)]:
            ix=list(range(7));g,t=c.group(j,ix,q,rows);self.assertEqual(t['higher_at_edge'],n);self.assertEqual(t['lower_at_edge'],7-n)
            h,_=c.group(j,ix[::-1],q[::-1],rows);self.assertEqual(set(g['full']['higher']),{6-i for i in h['full']['higher']})
    def test_duplicate_index(self):
        with self.assertRaisesRegex(ValueError,'indices'):c.group('1',[2,2],[(107,),(109,)],[(1,0,0,0)]*2)
