import itertools
import math
import unittest
import tempfile
import shutil
from pathlib import Path
import json
from collections import Counter
import verify_confidence as c


class AggregateChecks(unittest.TestCase):
    def test_entire_public_record(self):
        self.assertEqual(len(c.verify()['endpoints']),12)

    def test_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as target:
            root=Path(target)/'evidence';shutil.copytree(c.ROOT,root)
            path=root/'checkpoint-records.json';history=json.loads(path.read_bytes())
            history['509-aligned'][1]['payload']='0'*64
            path.write_text(json.dumps(history))
            with self.assertRaisesRegex(ValueError,'checkpoint link'):c.verify(root)

    def test_swapped_control(self):
        with tempfile.TemporaryDirectory() as target:
            root=Path(target)/'evidence';shutil.copytree(c.ROOT,root)
            path=root/'parent'/'report.json';report=json.loads(path.read_bytes());ep=report['endpoints']
            ep['509-replay']=ep['503-replay'];path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'control report'):c.verify(root)

    def test_no_changes(self):
        self.assertEqual(c.exact_percentiles({0:872},872),[0.,0.])

    def test_fully_enumerated_small_examples(self):
        for v in [[-3,-1,1,2,3],[-2,0,0,1],[-1,0,0,0,0],[1,1,2,3],[0,2,3]]:
            n=len(v);samples=sorted(sum(x)/(3*n) for x in itertools.product(v,repeat=n))
            self.assertEqual(c.exact_percentiles(Counter(v),n),[samples[math.ceil(q*len(samples))-1] for q in (.025,.975)])

    def test_bad_mass_and_types(self):
        for bad in ({0:1},{-4:2},{True:2},{0:True,1:1},{1:-1,0:3}):
            with self.assertRaises(ValueError):c.exact_percentiles(bad,2)

    def test_sign_reversal(self):
        p=[{'corrected':1,'newly_wrong':0}]+[{'corrected':0,'newly_wrong':0}]*2
        self.assertEqual(c.changes({'+00':1,'000':871},p),{1:1,0:871})
        with self.assertRaises(ValueError):c.changes({'-00':1,'000':871},p)

    def test_balanced_within_row(self):
        p=[{'corrected':a,'newly_wrong':b} for a,b in ((1,0),(0,1),(0,0))]
        self.assertEqual(c.changes({'+-0':1,'000':871},p),{0:872})


if __name__=='__main__':unittest.main()
