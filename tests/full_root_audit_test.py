"""Post-run tests, not part of the historical test_*.py source lock."""
from pathlib import Path
import runpy

import pytest

AUDIT = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts' / 'audit_full_root.py'))


def test_recorded_aggregates_and_hashes():
    _, report = AUDIT['public']()
    assert report['primary_mean_l2sp_minus_sham'] == 11 / (872 * 4)


@pytest.mark.parametrize('invalid', [False, True, 0., 1., '1', None, -1, 2])
def test_loose_membership_is_not_enough(invalid):
    with pytest.raises(ValueError, match='binary integer'):
        AUDIT['strict_predictions']([0, invalid], 2)


def test_valid_predictions_and_length():
    assert AUDIT['strict_predictions']([0, 1], 2) == [0, 1]
    with pytest.raises(ValueError, match='binary integer'):
        AUDIT['strict_predictions']([0, 1], 3)


def test_changes_cannot_be_permuted_between_pairs():
    _, report = AUDIT['public']()
    patterns = AUDIT['read'](AUDIT['EVIDENCE'] / 'change-patterns.json')
    patterns['+000'] -= 1
    patterns['000+'] += 1
    with pytest.raises(ValueError, match='corrected'):
        AUDIT['audit_counts'](patterns, report['paired'])
