"""No private data or NumPy required."""
import unittest
from unittest.mock import patch
from pathlib import Path
import verify_proxy as v
class Interface(unittest.TestCase):
    def test_relative_parent(self):
        path=v.ROOT/'..'/v.ROOT.name
        self.assertEqual(v.parent_folder(path),v.ROOT)
    def test_not_folder(self):
        with self.assertRaises(ValueError):v.parent_folder(v.ROOT/'PLAN.md')
    def test_changed_destination(self):
        with patch.object(Path,'resolve',return_value=v.ROOT/'different'):
            with self.assertRaises(ValueError):v.parent_folder(v.ROOT)
    def test_unpaired_parents(self):
        with self.assertRaisesRegex(ValueError,'both extracted'):v.run(lexical=v.ROOT)
    def test_integrity(self):
        r=v.load(v.ROOT/'aggregate.json',v.AGG);rows=v.table_rows(r,v.summarize(r['folds'],r['net_intervals']))
        self.assertEqual(len(rows),28);self.assertEqual(len(set(rows)),28)
        for row in rows:self.assertIn(row,(v.ROOT/'README.md').read_text().splitlines())
