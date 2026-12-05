"""Check Triton's probabilities against the MLflow model's (#144)."""

import numpy as np
import numpy.typing as npt

from guardian_layer.mlops.triton.exceptions import PredictionMismatchError
from guardian_layer.mlops.triton.schema import Comparison
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


class PredictionComparer:
    """Every probability within `atol`, and the same top class on every row.

    A row whose expected top two classes are within `atol` of each other is a
    near-tie: its top class may flip without failing.
    """

    def __init__(self, atol: float) -> None:
        self.atol = atol

    def compare(
        self,
        expected: npt.NDArray[np.float32],
        actual: npt.NDArray[np.float32],
    ) -> Comparison:
        self.check_shape(expected, actual)
        self.check_finite(actual)
        comparison = self.check_tolerance(expected, actual)
        self.check_top_class(expected, actual, comparison)
        logger.info(
            "Triton matches MLflow on %d rows, max diff %.3g",
            comparison.rows,
            comparison.max_abs_diff,
        )
        return comparison

    def check_shape(
        self, expected: npt.NDArray[np.float32], actual: npt.NDArray[np.float32]
    ) -> None:
        if expected.shape != actual.shape:
            raise PredictionMismatchError(
                f"shape {actual.shape} from Triton, {expected.shape} expected"
            )

    def check_finite(self, actual: npt.NDArray[np.float32]) -> None:
        missing = np.flatnonzero(~np.isfinite(actual).all(axis=1))
        if missing.size:
            raise PredictionMismatchError(
                f"row {int(missing[0])}: Triton answered NaN or inf"
            )

    def check_tolerance(
        self, expected: npt.NDArray[np.float32], actual: npt.NDArray[np.float32]
    ) -> Comparison:
        """Every probability within `atol`; reports the worst row."""
        diff = np.abs(expected - actual).max(axis=1)
        worst = int(diff.argmax())
        max_abs_diff = float(diff[worst])
        if max_abs_diff > self.atol:
            raise PredictionMismatchError(
                f"row {worst}: max diff {max_abs_diff:.3g} > atol {self.atol:g} "
                f"(class {expected[worst].argmax()} expected, "
                f"{actual[worst].argmax()} from Triton)"
            )
        return Comparison(
            rows=len(expected), max_abs_diff=max_abs_diff, worst_row=worst
        )

    def check_top_class(
        self,
        expected: npt.NDArray[np.float32],
        actual: npt.NDArray[np.float32],
        comparison: Comparison,
    ) -> None:
        """Same top class on every row, except near-ties."""
        expected_class = expected.argmax(axis=1)
        actual_class = actual.argmax(axis=1)
        top_two = np.sort(expected, axis=1)[:, -2:]
        near_tie = top_two[:, 1] - top_two[:, 0] <= self.atol
        flipped = np.flatnonzero((expected_class != actual_class) & ~near_tie)
        if flipped.size:
            row = int(flipped[0])
            raise PredictionMismatchError(
                f"row {row}: class {expected_class[row]} expected, "
                f"class {actual_class[row]} from Triton "
                f"(max diff {comparison.max_abs_diff:.3g}, atol {self.atol:g})"
            )
