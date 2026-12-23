"""RepositoryBuilder + folder hash + expected results file (#144)."""

from pathlib import Path

import numpy as np
import polars as pl

from guardian_layer.mlops.triton.pipeline.expected import ExpectedResults
from guardian_layer.mlops.triton.pipeline.formats import XgboostUbj
from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
from guardian_layer.mlops.triton.pipeline.repository import RepositoryBuilder
from guardian_layer.mlops.triton.schema import (
    ExportSample,
    ModelFile,
    ModelRef,
    SourceModel,
)
from guardian_layer.utils.helpers import folder_sha256

MODEL_BYTES = b"\x7b\x00ubj-model\xff"
META_BYTES = b'{"threshold": 0.885}'


def source(tmp_path: Path) -> SourceModel:
    model = tmp_path / "src" / "model.ubj"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(MODEL_BYTES)
    meta = tmp_path / "src" / "meta" / "meta.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_bytes(META_BYTES)
    return SourceModel(
        ref=ModelRef("short_window", "3", "run-1", "s3://datasets/x.parquet"),
        file=ModelFile(model, "ubj", num_feature=4, num_class=3),
        predict=np.asarray,  # the builder never predicts
        meta_path=meta,
    )


def build(tmp_path: Path, out: str) -> Path:
    builder = RepositoryBuilder(ModelConfigRenderer(1024), "meta.json")
    return builder.build(source(tmp_path), XgboostUbj(), tmp_path / out)


def relative_files(root: Path) -> list[str]:
    return sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    )


def test_layout(tmp_path: Path) -> None:
    model_dir = build(tmp_path, "out")
    assert model_dir == tmp_path / "out" / "short_window"
    assert relative_files(tmp_path / "out") == [
        "short_window/3/meta.json",
        "short_window/3/model.ubj",
        "short_window/config.pbtxt",
    ]
    assert 'default_model_filename: "model.ubj"' in (
        model_dir / "config.pbtxt"
    ).read_text(encoding="utf-8")


def test_model_bytes_identical(tmp_path: Path) -> None:
    model_dir = build(tmp_path, "out")
    assert (model_dir / "3" / "model.ubj").read_bytes() == MODEL_BYTES


def test_meta_json_sits_next_to_the_model(tmp_path: Path) -> None:
    # deploy copies the whole version folder, so Flink finds the served model's meta
    model_dir = build(tmp_path, "out")
    assert (model_dir / "3" / "meta.json").read_bytes() == META_BYTES


def test_hash_stable_across_builds(tmp_path: Path) -> None:
    build(tmp_path, "a")
    build(tmp_path, "b")
    assert folder_sha256(tmp_path / "a") == folder_sha256(tmp_path / "b")


def test_hash_changes_with_content(tmp_path: Path) -> None:
    model_dir = build(tmp_path, "a")
    before = folder_sha256(tmp_path / "a")
    (model_dir / "3" / "model.ubj").write_bytes(b"other")
    assert folder_sha256(tmp_path / "a") != before


def sample() -> ExportSample:
    return ExportSample(
        features=np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32),
        labels=pl.Series("label", ["normal", "spike"]),
        feature_names=("feat_b", "feat_a"),
    )


def test_expected_columns_and_dtypes(tmp_path: Path) -> None:
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
    path = tmp_path / "expected" / "sample.parquet"
    ExpectedResults().write(sample(), probabilities, path)
    frame = pl.read_parquet(path)
    assert frame.columns == [
        "feat_b",
        "feat_a",
        "proba_0",
        "proba_1",
        "proba_2",
        "predicted_class",
        "label",
    ]
    assert frame["feat_a"].dtype == pl.Float32
    assert frame["proba_2"].dtype == pl.Float32
    assert frame["predicted_class"].to_list() == [0, 2]
    assert frame["label"].to_list() == ["normal", "spike"]
    assert np.isnan(frame["feat_a"][0])


def test_expected_bytes_deterministic(tmp_path: Path) -> None:
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
    ExpectedResults().write(sample(), probabilities, tmp_path / "a.parquet")
    ExpectedResults().write(sample(), probabilities, tmp_path / "b.parquet")
    assert (tmp_path / "a.parquet").read_bytes() == (
        tmp_path / "b.parquet"
    ).read_bytes()
