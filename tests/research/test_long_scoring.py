"""The 24 h model's alarm thresholds per sampling rate (#186)."""

import numpy as np

from research.shared.long_scoring import rate_thresholds

DAY = 86400.0
DENSE, SPARSE = 1.0, 2.0  # readings per second


def rows(rate: float, quiet: int, noisy: int):
    """Scores, truth and rate: clean rows at 0.1 or 0.9, 30 faults at 0.95."""
    scores = np.repeat([0.1, 0.9, 0.95], [quiet, noisy, 30])
    truth = np.repeat([0, 0, 1], [quiet, noisy, 30])
    return scores, truth, np.full(len(scores), rate)


def both(*parts):
    return [np.concatenate(columns) for columns in zip(*parts, strict=True)]


def test_only_a_rate_over_budget_gets_its_own_threshold():
    data = both(rows(DENSE, 80, 20), rows(SPARSE, 100, 0))
    assert rate_thresholds(*data, 0.5, DAY) == {DENSE: 0.9, SPARSE: 0.5}


def test_rates_within_budget_share_the_pooled_threshold():
    data = both(rows(DENSE, 100, 0), rows(SPARSE, 100, 0))
    assert rate_thresholds(*data, 0.5, DAY) == {}


def test_a_rate_with_no_clean_rows_keeps_the_pooled_threshold():
    # a rate with faults only has NaN false-alarm rate: stays at pooled, never -inf
    data = both(rows(DENSE, 80, 20), rows(SPARSE, 0, 0))
    assert rate_thresholds(*data, 0.5, DAY) == {DENSE: 0.9, SPARSE: 0.5}
