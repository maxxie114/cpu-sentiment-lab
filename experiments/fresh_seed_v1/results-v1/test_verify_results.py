"""Run with python -m unittest -v test_verify_results, from this directory."""
import unittest
import verify_results as check


class PublicRecords(unittest.TestCase):
    def test_study(self):
        self.assertEqual(len(check.verify()['endpoints']), 9)

    def test_pattern_direction_is_not_interchangeable(self):
        h = {'anonymous_patterns':{'000':871,'+00':1}, 'unique_rows_changing':1}
        x = [dict(corrected=v,newly_wrong=0) for v in (1,0,0)]
        check.changes(h,x)
        with self.assertRaises(ValueError):
            check.changes(h, list(reversed(x)))

    def test_invalid_pattern_symbol(self):
        h = {'anonymous_patterns':{'00x':872}, 'unique_rows_changing':872}
        with self.assertRaisesRegex(ValueError, 'pattern'):
            check.changes(h,[{}]*3)


if __name__=='__main__':
    unittest.main()
