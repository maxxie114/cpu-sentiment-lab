import unittest
import verify_clause as v
class Metrics(unittest.TestCase):
    def setUp(self):self.d=v.read(v.BASE/'report.json')['summary']
    def test_report(self):v.verify(self.d)
    def test_gate(self):
        self.d['eligible']=False
        with self.assertRaises(ValueError):v.verify(self.d)
    def test_difference(self):
        self.d['contrast']['mean']+=.1
        with self.assertRaises(ValueError):v.verify(self.d)
    def test_interaction(self):
        self.d['teacher']['interaction']['mean']=0
        with self.assertRaises(ValueError):v.verify(self.d)
    def test_joint(self):
        self.d['student']['both_expected']=1000
        with self.assertRaises(ValueError):v.verify(self.d)
