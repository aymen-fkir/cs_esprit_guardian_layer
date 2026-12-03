"""SplitSampler: a deterministic, label-covering sample of the test split (#144)."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from guardian_layer.mlops.triton.exceptions import (
    EmptyTestSplitError,
    FeatureCountMismatchError,
    MissingDatasetError,
)
from guardian_layer.mlops.triton.pipeline.sample import SplitSampler, storage_options
from guardian_layer.training.datasets.config import S3Settings


def write(
    path: Path,
    labels: list[str],
    split: str = "test",
    extra: pl.DataFrame | None = None,
) -> str:
    rows = len(labels)
    frame = pl.DataFrame(
        {
            "label": labels,
            "split": [split] * rows,
            "window_end": list(range(rows)),
            "feat_b": [float(i) for i in range(rows)],
            "feat_a": [float(-i) for i in range(rows)],
        }
    )
    if extra is not None:
        frame = pl.concat([frame, extra])
    frame.write_parquet(path)
    return str(path)


def sampler(rows: int = 100, per_class: int = 5) -> SplitSampler:
    return SplitSampler(rows, per_class, storage_options={})


def test_only_test_rows(tmp_path: Path) -> None:
    train = pl.DataFrame(
        {
            "label": ["normal"] * 10,
            "split": ["train"] * 10,
            "window_end": list(range(100, 110)),
            "feat_b": [999.0] * 10,
            "feat_a": [999.0] * 10,
        }
    )
    uri = write(tmp_path / "d.parquet", ["normal"] * 20, extra=train)
    sample = sampler().sample(uri, 2)
    assert sample.features.shape == (20, 2)
    assert not np.any(sample.features == 999.0)


def test_every_label_present(tmp_path: Path) -> None:
    labels = ["normal"] * 990 + ["spike"] * 10
    uri = write(tmp_path / "d.parquet", labels)
    sample = sampler(100, 5).sample(uri, 2)
    assert sample.features.shape[0] == 100
    assert sample.labels.to_list().count("spike") >= 5


def test_small_split_takes_all(tmp_path: Path) -> None:
    uri = write(tmp_path / "d.parquet", ["normal"] * 30)
    sample = sampler(100).sample(uri, 2)
    assert sample.features.shape[0] == 30
    assert len(np.unique(sample.features[:, 0])) == 30


def test_class_smaller_than_minimum(tmp_path: Path) -> None:
    uri = write(tmp_path / "d.parquet", ["normal"] * 200 + ["drift"] * 2)
    sample = sampler(50, 5).sample(uri, 2)
    assert sample.labels.to_list().count("drift") == 2
    assert sample.features.shape[0] == 50
    assert len(np.unique(sample.features[:, 0])) == 50  # no row twice


def test_one_class_only(tmp_path: Path) -> None:
    uri = write(tmp_path / "d.parquet", ["normal"] * 300)
    sample = sampler(50, 5).sample(uri, 2)
    assert sample.features.shape[0] == 50
    assert len(np.unique(sample.features[:, 0])) == 50


def test_rows_in_window_end_order(tmp_path: Path) -> None:
    uri = write(tmp_path / "d.parquet", ["normal"] * 300 + ["spike"] * 3)
    sample = sampler(40, 5).sample(uri, 2)
    order = sample.features[:, 0]  # feat_b == window_end
    assert np.all(np.diff(order) > 0)


def test_deterministic(tmp_path: Path) -> None:
    uri = write(tmp_path / "d.parquet", ["normal"] * 500 + ["spike"] * 7)
    first = sampler(60, 5).sample(uri, 2)
    second = sampler(60, 5).sample(uri, 2)
    np.testing.assert_array_equal(first.features, second.features)


def test_float32_and_column_order(tmp_path: Path) -> None:
    uri = write(tmp_path / "d.parquet", ["normal"] * 10)
    sample = sampler().sample(uri, 2)
    assert sample.features.dtype == np.float32
    assert sample.feature_names == ("feat_b", "feat_a")


def test_nan_kept(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {
            "label": ["normal", "normal"],
            "split": ["test", "test"],
            "window_end": [0, 1],
            "feat_a": [float("nan"), 1.0],
        }
    )
    frame.write_parquet(tmp_path / "d.parquet")
    sample = sampler().sample(str(tmp_path / "d.parquet"), 1)
    assert np.isnan(sample.features[0, 0])


def test_empty_split_raises(tmp_path: Path) -> None:
    uri = write(tmp_path / "d.parquet", ["normal"] * 5, split="train")
    with pytest.raises(EmptyTestSplitError):
        sampler().sample(uri, 2)


def test_feature_count_mismatch_raises(tmp_path: Path) -> None:
    uri = write(tmp_path / "d.parquet", ["normal"] * 5)
    with pytest.raises(FeatureCountMismatchError, match="3"):
        sampler().sample(uri, 3)


def test_unreadable_dataset_raises(tmp_path: Path) -> None:
    uri = str(tmp_path / "missing.parquet")
    with pytest.raises(MissingDatasetError, match="missing.parquet"):
        sampler().sample(uri, 2)


def test_missing_column_raises(tmp_path: Path) -> None:
    pl.DataFrame({"label": ["normal"], "feat_a": [1.0]}).write_parquet(
        tmp_path / "d.parquet"
    )
    with pytest.raises(MissingDatasetError, match="split"):
        sampler().sample(str(tmp_path / "d.parquet"), 1)


def test_storage_options_maps_the_training_s3_settings() -> None:
    s3 = S3Settings("https://example.test/s3", "eu-west-1", "ak", "sk")
    assert storage_options(s3) == {
        "aws_endpoint_url": "https://example.test/s3",
        "aws_region": "eu-west-1",
        "aws_access_key_id": "ak",
        "aws_secret_access_key": "sk",
    }
