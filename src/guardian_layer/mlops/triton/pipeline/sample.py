"""Test rows the Triton export validates on (#144).

The model's own test data: the run's `dataset_uri` Parquet (#140), rows with
`split == "test"`. The first N rows by time could all be one quiet stretch of
"normal", so the sample takes a minimum of every label class, then fills up with
rows spread evenly over the whole split. No randomness: the same file always gives
the same sample.
"""

import numpy as np
import numpy.typing as npt
import polars as pl

from guardian_layer.mlops.triton.exceptions import (
    EmptyTestSplitError,
    FeatureCountMismatchError,
    MissingDatasetError,
)
from guardian_layer.mlops.triton.schema import ExportSample
from guardian_layer.training.datasets.config import S3Settings
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = ("split", "label", "window_end")
FEATURE_PREFIX = "feat_"
TEST_SPLIT = "test"


def storage_options(s3: S3Settings) -> dict[str, str]:
    """polars `storage_options` for the dataset bucket; holds the keys: never log."""
    return {
        "aws_endpoint_url": s3.endpoint,
        "aws_region": s3.region,
        "aws_access_key_id": s3.access_key,
        "aws_secret_access_key": s3.secret_key,
    }


def evenly(count: int, wanted: int) -> npt.NDArray[np.int64]:
    """`wanted` indices out of `count`, evenly spaced, first and last included."""
    if wanted <= 0:
        return np.empty(0, dtype=np.int64)
    # spacing (count-1)/(wanted-1) >= 1 when wanted <= count, so no index repeats
    return np.linspace(0, count - 1, wanted).round().astype(np.int64)


class SplitSampler:
    """Picks the validation sample from a dataset's test split."""

    def __init__(
        self,
        sample_rows: int,
        min_rows_per_class: int,
        storage_options: dict[str, str],
    ) -> None:
        self.sample_rows = sample_rows
        self.min_rows_per_class = min_rows_per_class
        self.storage_options = storage_options

    def sample(self, dataset_uri: str, num_feature: int) -> ExportSample:
        test = self.test_rows(self.read(dataset_uri), dataset_uri)
        features = [name for name in test.columns if name.startswith(FEATURE_PREFIX)]
        if len(features) != num_feature:
            raise FeatureCountMismatchError(
                f"{dataset_uri} has {len(features)} feature columns, the model "
                f"expects {num_feature}"
            )
        picked = test[self.pick(test["label"].to_numpy())]
        logger.info(
            "Sampled %d of %d test rows from %s; rows per label: %s",
            picked.height,
            test.height,
            dataset_uri,
            dict(picked["label"].value_counts(sort=True).iter_rows()),
        )
        return ExportSample(
            features=picked.select(features).to_numpy().astype(np.float32),
            labels=picked["label"],
            feature_names=tuple(features),
        )

    def read(self, dataset_uri: str) -> pl.DataFrame:
        try:
            return pl.read_parquet(dataset_uri, storage_options=self.storage_options)
        except (OSError, pl.exceptions.PolarsError) as error:
            raise MissingDatasetError(f"cannot read {dataset_uri}: {error}") from error

    def test_rows(self, frame: pl.DataFrame, dataset_uri: str) -> pl.DataFrame:
        missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
        if missing:
            raise MissingDatasetError(f"{dataset_uri} lacks columns {missing}")
        test = frame.filter(pl.col("split") == TEST_SPLIT).sort(
            "window_end", maintain_order=True
        )
        if test.is_empty():
            raise EmptyTestSplitError(f"{dataset_uri} has no {TEST_SPLIT!r} rows")
        return test

    def pick(self, labels: npt.NDArray[np.generic]) -> npt.NDArray[np.int64]:
        """Row indices, ascending (time order): every class's minimum first, then
        evenly spread rows up to sample_rows."""
        count = len(labels)
        if count <= self.sample_rows:
            return np.arange(count, dtype=np.int64)
        taken: set[int] = set()
        for label in sorted(set(labels.tolist()), key=str):
            rows = np.flatnonzero(labels == label)
            wanted = min(self.min_rows_per_class, len(rows))
            taken.update(rows[evenly(len(rows), wanted)].tolist())
        remaining = self.sample_rows - len(taken)
        if remaining > 0:
            rest = np.setdiff1d(np.arange(count), np.fromiter(taken, dtype=np.int64))
            taken.update(rest[evenly(len(rest), remaining)].tolist())
        return np.array(sorted(taken), dtype=np.int64)
