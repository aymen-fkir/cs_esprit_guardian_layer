"""PredictionComparer: Triton agrees with the MLflow model within atol (#144)."""

import numpy as np
import numpy.typing as npt
import pytest

from guardian_layer.mlops.triton.exceptions import PredictionMismatchError
from guardian_layer.mlops.triton.pipeline.compare import PredictionComparer

ATOL = 1e-5


def probabilities() -> npt.NDArray[np.float32]:
    rows = np.tile(np.array([0.7, 0.2, 0.1], dtype=np.float32), (10, 1))
    return rows


def test_equal_passes() -> None:
    expected = probabilities()
    result = PredictionComparer(ATOL).compare(expected, expected.copy())
    assert result.rows == 10
    assert result.max_abs_diff == 0.0


def test_within_atol_passes() -> None:
    expected = probabilities()
    actual = expected + np.float32(5e-6)
    result = PredictionComparer(ATOL).compare(expected, actual)
    assert result.max_abs_diff <= ATOL


def test_beyond_atol_fails() -> None:
    expected = probabilities()
    actual = expected.copy()
    actual[3, 1] += np.float32(1e-3)
    with pytest.raises(PredictionMismatchError, match="row 3"):
        PredictionComparer(ATOL).compare(expected, actual)


def test_label_flip_fails() -> None:
    expected = probabilities()
    actual = expected.copy()
    # every value moves 0.009 (inside atol 0.01) but the top class flips, and the
    # expected gap 0.015 is wider than atol: not a near-tie
    expected[2] = [0.405, 0.390, 0.205]
    actual[2] = [0.396, 0.399, 0.205]
    with pytest.raises(PredictionMismatchError, match="row 2.*class"):
        PredictionComparer(0.01).compare(expected, actual)


def test_near_tie_flip_passes() -> None:
    expected = probabilities()
    expected[4] = [0.450000, 0.449995, 0.1]
    actual = expected.copy()
    actual[4] = [0.449996, 0.450000, 0.1]
    PredictionComparer(ATOL).compare(expected, actual)


def test_shape_mismatch_fails() -> None:
    with pytest.raises(PredictionMismatchError, match="shape"):
        PredictionComparer(ATOL).compare(probabilities(), probabilities()[:, :2])


def test_worst_row_reported() -> None:
    expected = probabilities()
    actual = expected.copy()
    actual[7, 0] -= np.float32(1e-3)
    actual[1, 0] -= np.float32(2e-5)
    with pytest.raises(PredictionMismatchError) as caught:
        PredictionComparer(ATOL).compare(expected, actual)
    assert "row 7" in str(caught.value)


@pytest.mark.parametrize("column", [0, 1])
def test_nan_output_fails(column: int) -> None:
    expected = probabilities()
    actual = expected.copy()
    actual[5, column] = np.nan  # column 0 is the row's top class
    with pytest.raises(PredictionMismatchError, match="row 5.*NaN"):
        PredictionComparer(ATOL).compare(expected, actual)


def test_check_shape_raises() -> None:
    with pytest.raises(PredictionMismatchError, match="shape"):
        PredictionComparer(ATOL).check_shape(probabilities(), probabilities()[:4])


def test_check_finite_raises() -> None:
    actual = probabilities()
    actual[6, 2] = np.inf
    with pytest.raises(PredictionMismatchError, match="row 6.*inf"):
        PredictionComparer(ATOL).check_finite(actual)


def test_check_tolerance_reports_worst_row() -> None:
    expected = probabilities()
    actual = expected.copy()
    actual[8, 2] += np.float32(4e-6)
    result = PredictionComparer(ATOL).check_tolerance(expected, actual)
    assert result.worst_row == 8
    assert result.rows == 10
    assert result.max_abs_diff == pytest.approx(4e-6, rel=1e-2)


def test_check_top_class_allows_near_tie() -> None:
    expected = probabilities()
    expected[4] = [0.450000, 0.449995, 0.1]
    actual = expected.copy()
    actual[4] = [0.449996, 0.450000, 0.1]
    comparer = PredictionComparer(ATOL)
    comparer.check_top_class(
        expected, actual, comparer.check_tolerance(expected, actual)
    )
