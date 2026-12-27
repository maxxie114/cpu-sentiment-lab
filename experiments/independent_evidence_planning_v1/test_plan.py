import unittest,math,itertools
import plan as p

class Planning(unittest.TestCase):
    def test_counts(self):self.assertEqual([p.critical(n) for n in [100,500,1000]],[96,462,916])
    def test_too_small(self):self.assertEqual(p.critical(28),29);self.assertEqual(p.critical(29),29)
    def test_endpoints(self):self.assertEqual(p.lower(100,0),0.);self.assertAlmostEqual(p.lower(100,100),.05**.01);self.assertAlmostEqual(p.upper(100,100,1.),1.)
    def test_probability(self):
        for n in range(1,15):
            for rate in [5,50,90,95]:
                values=list(p.numerators(n,rate,n));self.assertEqual(values[-1],100**n)
                for j,v in enumerate(values):self.assertEqual(v,sum(math.comb(n,i)*(100-rate)**i*rate**(n-i) for i in range(j+1)))
    def test_bound(self):
        for k in (900,915,916):self.assertAlmostEqual(p.upper(1000,k,p.lower(1000,k)),.05,places=10)
    def test_grid(self):
        with self.assertRaises(ValueError):p.row(51)
    def test_group_size(self):
        with self.assertRaises(ValueError):p.grouped(100,7,.4,.9)
    def test_null_correlation(self):
        z=p.grouped(60,1,0.,.91)
        for a,b in zip(z,p.grouped(60,10,0.,.91)):self.assertAlmostEqual(a,b)
    def test_full_correlation(self):
        a=p.grouped(60,10,1.,.9);b=p.grouped(6,1,0.,.9);self.assertEqual(a[::10],b);self.assertFalse(any(v for j,v in enumerate(a) if j%10))
    def test_conditional_variance(self):
        for rho in (0.,.1,.3,1.):
            a=p.grouped(100,5,rho,.9);self.assertAlmostEqual(sum((j-10)**2*x for j,x in enumerate(a)),9*(1+4*rho))
    def test_mixture(self):
        a=p.grouped(4,2,.5,.5);self.assertEqual(a,[9/64,12/64,22/64,12/64,9/64])
    def test_attainability(self):self.assertEqual(p.cluster_row(10,1.)['critical'],960)
