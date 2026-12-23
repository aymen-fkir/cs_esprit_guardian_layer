"""ModelSource: one registered version -> file, format, shapes, dataset (#144)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pytest
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from guardian_layer.mlops.model_loading.exceptions import (
    UnreadableModelError,
    UnsupportedFlavorError,
)
from guardian_layer.mlops.triton.exceptions import (
    MissingDatasetError,
    MissingMetaError,
    MissingRunError,
    ModelVersionNotFoundError,
    UnsupportedModelFormatError,
)
from guardian_layer.mlops.triton.pipeline.source import ModelSource

DATASET = "s3://datasets/short/x.parquet"
META = b'{"threshold": 0.885}'


def train() -> XGBClassifier:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(60, 5)).astype(np.float32)
    labels = np.arange(60) % 3
    model = XGBClassifier(n_estimators=3, max_depth=2)
    model.fit(features, labels)
    return model


@dataclass
class FakeRun:
    tags: dict[str, str]

    @property
    def data(self) -> "FakeRun":
        return self


@dataclass
class FakeVersion:
    name: str
    version: str
    run_id: str | None


@dataclass
class FakeClient:
    tags: dict[str, Any] = field(default_factory=lambda: {"dataset_uri": DATASET})
    known: bool = True
    run_id: str | None = "run-1"
    meta: bytes | None = META
    asked: list[str] = field(default_factory=list)

    def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
        self.asked.append(path)
        if self.meta is None:
            raise MlflowException("no such file", error_code=RESOURCE_DOES_NOT_EXIST)
        target = Path(dst_path) / Path(path).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.meta)
        return str(target)

    def get_model_version(self, name: str, version: str) -> FakeVersion:
        if not self.known:
            raise MlflowException("no such version", error_code=RESOURCE_DOES_NOT_EXIST)
        return FakeVersion(name, version, self.run_id)

    def get_run(self, run_id: str) -> FakeRun:
        return FakeRun(tags=self.tags)


def saving(save: Any) -> Any:
    """A `download` that writes a saved model instead of fetching one."""

    def download(uri: str, dst: Path) -> Path:
        target = dst / "model"
        save(target)
        return target

    return download


def source(client: FakeClient, save: Any) -> ModelSource:
    return ModelSource(client, "dataset_uri", "meta.json", download=saving(save))  # type: ignore[arg-type]


def test_fetch_downloads_only_the_run_meta_json(tmp_path: Path) -> None:
    # #194: Flink reads the thresholds from the meta.json next to the served model
    model = train()
    client = FakeClient()
    fetched = source(client, lambda p: mlflow.xgboost.save_model(model, str(p))).fetch(
        "short_window", "3", tmp_path
    )
    assert client.asked == ["training/model/meta.json"]
    assert fetched.meta_path.read_bytes() == META


def test_run_without_meta_json_raises(tmp_path: Path) -> None:
    with pytest.raises(MissingMetaError, match="meta.json"):
        source(FakeClient(meta=None), lambda p: None).fetch(
            "short_window", "3", tmp_path
        )


def test_fetch_reads_format_shape_and_dataset_uri(tmp_path: Path) -> None:
    model = train()
    fetched = source(
        FakeClient(), lambda p: mlflow.xgboost.save_model(model, str(p))
    ).fetch("short_window", "3", tmp_path)
    assert fetched.file.model_format == "ubj"
    assert fetched.file.num_feature == 5
    assert fetched.file.num_class == 3
    assert fetched.file.path.name == "model.ubj"
    assert fetched.ref.dataset_uri == DATASET
    assert fetched.ref.run_id == "run-1"
    assert fetched.ref.version == "3"
    sample = np.zeros((2, 5), dtype=np.float32)
    np.testing.assert_array_equal(fetched.predict(sample), model.predict_proba(sample))


def test_json_format_is_accepted(tmp_path: Path) -> None:
    model = train()
    fetched = source(
        FakeClient(),
        lambda p: mlflow.xgboost.save_model(model, str(p), model_format="json"),
    ).fetch("short_window", "3", tmp_path)
    assert fetched.file.model_format == "json"
    assert fetched.file.path.name == "model.json"


def test_missing_version_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelVersionNotFoundError, match="short_window"):
        source(FakeClient(known=False), lambda p: None).fetch(
            "short_window", "9", tmp_path
        )


def test_non_xgboost_flavor_raises(tmp_path: Path) -> None:
    model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(UnsupportedFlavorError):
        source(FakeClient(), lambda p: mlflow.sklearn.save_model(model, str(p))).fetch(
            "short_window", "3", tmp_path
        )


def test_missing_dataset_tag_raises(tmp_path: Path) -> None:
    model = train()
    with pytest.raises(MissingDatasetError, match="dataset_uri"):
        source(
            FakeClient(tags={}), lambda p: mlflow.xgboost.save_model(model, str(p))
        ).fetch("short_window", "3", tmp_path)


def test_corrupt_model_file_raises(tmp_path: Path) -> None:
    model = train()

    def save_corrupt(path: Path) -> None:
        mlflow.xgboost.save_model(model, str(path))
        (path / "model.ubj").write_bytes(b"junk")

    with pytest.raises(UnreadableModelError):
        source(FakeClient(), save_corrupt).fetch("short_window", "3", tmp_path)


def save_unservable_format(path: Path) -> None:
    mlflow.xgboost.save_model(train(), str(path))
    mlmodel = Model.load(str(path / "MLmodel"))
    mlmodel.flavors["xgboost"]["model_format"] = "deprecated"
    mlmodel.save(str(path / "MLmodel"))


def test_format_triton_cannot_serve_raises(tmp_path: Path) -> None:
    # loading is shared with the gate; the Triton format check is the export's own
    with pytest.raises(UnsupportedModelFormatError, match="deprecated"):
        source(FakeClient(), save_unservable_format).fetch(
            "short_window", "3", tmp_path
        )


def test_picks_registered_flavor_among_many(tmp_path: Path) -> None:
    model = train()

    def save(path: Path) -> None:
        mlflow.xgboost.save_model(model, str(path))
        assert list(Model.load(str(path / "MLmodel")).flavors) == [
            "python_function",
            "xgboost",
        ]

    fetched = source(FakeClient(), save).fetch("short_window", "3", tmp_path)
    assert fetched.file.num_class == 3


def test_no_registered_flavor_raises(tmp_path: Path) -> None:
    model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(UnsupportedFlavorError, match="xgboost"):
        source(FakeClient(), lambda p: mlflow.sklearn.save_model(model, str(p))).fetch(
            "short_window", "3", tmp_path
        )


def test_none_run_id_raises(tmp_path: Path) -> None:
    with pytest.raises(MissingRunError, match="short_window"):
        source(FakeClient(run_id=None), lambda p: None).fetch(
            "short_window", "3", tmp_path
        )


def test_missing_flavor_data_raises(tmp_path: Path) -> None:
    model = train()

    def save_without_data(path: Path) -> None:
        mlflow.xgboost.save_model(model, str(path))
        mlmodel = Model.load(str(path / "MLmodel"))
        del mlmodel.flavors["xgboost"]["data"]
        mlmodel.save(str(path / "MLmodel"))

    with pytest.raises(UnsupportedFlavorError, match="data"):
        source(FakeClient(), save_without_data).fetch("short_window", "3", tmp_path)


def test_non_text_dataset_tag_raises(tmp_path: Path) -> None:
    model = train()
    with pytest.raises(MissingDatasetError, match="dataset_uri"):
        source(
            FakeClient(tags={"dataset_uri": 7}),
            lambda p: mlflow.xgboost.save_model(model, str(p)),
        ).fetch("short_window", "3", tmp_path)
