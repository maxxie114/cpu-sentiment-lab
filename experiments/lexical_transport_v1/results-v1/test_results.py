import itertools,unittest,math
from collections import Counter
import verify_transport_results as v
import sharing
class Check(unittest.TestCase):
    def setUp(self):
        self.q=v.read(v.BASE/'transport'/'report.json');self.j=v.read(v.BASE/'sharing.json')['counts'];self.h=v.read(v.BASE/'transport'/'audit.json')['patterns'];self.k='full_minus_base'
    def pair(self):return v.pairs(self.k,self.q['contrasts'][self.k],self.h[self.k],self.j,self.q['endpoints'])
    def test_entire_package(self):
        a,b,c=v.verify();self.assertEqual(len(b),3);self.assertEqual(c['n'],872)
    def test_pair(self):self.assertEqual(sum(self.pair().values()),872)
    def test_changed_endpoint(self):
        self.q['endpoints']['old-l2sp-461-base']['correct']+=1
        with self.assertRaises(ValueError):self.pair()
    def test_sample_sd(self):
        self.q['contrasts'][self.k]['sample_sd']+=.1
        with self.assertRaises(ValueError):self.pair()
    def test_bad_direction(self):
        self.q['contrasts'][self.k]['pairs'][0]['fixed']+=1
        with self.assertRaises(ValueError):self.pair()
    def test_joint_mismatch(self):
        self.j['400']=10
        with self.assertRaises(ValueError):self.pair()
    def test_unpaired_loss(self):
        self.q['contrasts'][self.k]['mean_ce_change']*=-1
        with self.assertRaises(ValueError):self.pair()
    def test_bad_pattern(self):
        self.h[self.k]={'0-2-':872}
        with self.assertRaises(ValueError):self.pair()
    def test_law(self):
        for x in [[-4,-3,0,2,4],[0,0,0],[1,2,1,2],[-1,0,0,3]]:
            n=len(x);y=sorted(sum(p)/(4*n) for p in itertools.product(x,repeat=n));self.assertEqual(v.quantiles(Counter(x)),[y[math.ceil(len(y)*q)-1] for q in (.025,.975)])
    def test_bad_law(self):
        for law in [{5:2},{2:True},{0:-1},{0:0}]:
            with self.assertRaises(ValueError):v.quantiles(law)
    def test_joint_direction(self):
        p={k+'-'+m:[0,int(m=='full'),0] for k in sharing.PARENTS for m in sharing.ORDER};self.assertEqual(sharing.table([0,1,1],p),{'444':1,'004':1,'000':1})
    def test_reject_non_integer(self):
        p={k+'-'+m:[True] for k in sharing.PARENTS for m in sharing.ORDER}
        with self.assertRaises(ValueError):sharing.table([0],p)
    def test_invalid_joint(self):
        for tab in [{'555':1},{'11':1},{'300':False},{'000':0}]:
            with self.assertRaises(ValueError):sharing.summarize(tab)
