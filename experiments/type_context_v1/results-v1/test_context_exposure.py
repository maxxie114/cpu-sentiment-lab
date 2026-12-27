import unittest
import context_exposure as e


class Coverage(unittest.TestCase):
    def fixture(self):
        counts=[1]*200;counts[105]=0
        seq=[[101]+[x]*(n-2)+[102] for x in (104,105) for n in (16,17,33)]
        records={f'{s}-{v}':([1]*6 if v=='context' else [1,1,1,0,0,0]) for v in ('replay','context') for s in e.SEEDS}
        return seq,counts,[1]*6,records

    def test_bins_and_joint_direction(self):
        c=e.tabulate(*self.fixture());r=e.summarize(c)
        self.assertEqual(c['missing']['up_to_16']['joint'][0][3],1)
        self.assertEqual((r['covered']['n'],r['missing']['n']),(3,3))
        self.assertEqual(r['missing']['standardized'],dict(replay=0.,context=1.))

    def test_strata_use_pooled_not_group_weights(self):
        c=e.tabulate(*self.fixture());x=c['covered']['up_to_16'];x['joint'][0][0]=6;x['n']=7
        m=c['missing']['up_to_16'];m['joint'][0][3]=0;m['joint'][0][0]=1
        r=e.summarize(c);self.assertAlmostEqual(r['missing']['standardized']['context'],1/3)
        self.assertAlmostEqual(r['missing']['context'],2/3);self.assertEqual(r['covered']['all_six_wrong'],6)

    def test_length_includes_special_tokens(self):
        _,counts,_,_=self.fixture();counts[101]=counts[102]=0
        for n,b in [(3,0),(16,0),(17,1),(32,1),(33,2),(64,2)]:
            self.assertEqual(e.group([101]+[104]*(n-2)+[102],counts),('covered',e.LENGTHS[b]))

    def test_bad_inputs(self):
        for case in ('bool','length','missing','padding'):
            s,c,g,r=self.fixture()
            if case=='bool':r['503-context'][0]=True
            elif case=='length':s[1]=[101]+[104]*63+[102]
            elif case=='padding':s[1][1]=0
            else:r.pop('509-replay')
            with self.assertRaises(ValueError):e.tabulate(s,c,g,r)

    def test_malformed_count_rejected(self):
        c=e.tabulate(*self.fixture());c['covered']['33_to_64']['n']+=1
        with self.assertRaises(ValueError):e.summarize(c)
