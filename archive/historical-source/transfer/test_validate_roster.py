import copy
import json
from pathlib import Path
import unittest
from validate_roster import validate


class RosterTest(unittest.TestCase):
    def setUp(self):
        self.r=json.loads((Path(__file__).parent/'review_roster.json').read_text())

    def test_unlabeled_leads_do_not_pass_sampling_gate(self):
        q=validate(self.r)
        self.assertEqual(q['distinct_films'],7)
        self.assertFalse(q['passes_metadata_count_checks_only'])

    def test_rejects_labels_and_predictions(self):
        for field in ('label','rating','prediction','sentence','text'):
            r=copy.deepcopy(self.r);r['items'][0][field]='forbidden'
            with self.assertRaises(ValueError):validate(r)

    def test_rejects_duplicate_film(self):
        r=copy.deepcopy(self.r);r['items'][1]['film']=r['items'][0]['film']
        with self.assertRaises(ValueError):validate(r)

    def test_rejects_non_https_url(self):
        r=copy.deepcopy(self.r);r['items'][0]['article_url']='http://example.com/'
        with self.assertRaises(ValueError):validate(r)


if __name__=='__main__':unittest.main()
