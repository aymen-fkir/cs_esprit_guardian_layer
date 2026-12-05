"""XGBoostLoader: an mlflow.xgboost folder -> file, sizes, predictions (#144)."""

from pathlib import Path
from typing import Any

import mlflow.xgboost
import numpy as np
import pytest
from mlflow.models import Model
from xgboost import XGBClassifier, XGBRegressor

from guardian_layer.mlops.triton.exceptions import (
    UnsupportedFlavorError,
    UnsupportedModelFormatError,
)
from guardian_layer.mlops.triton.loaders.xgboost import XGBoostLoader

FEATURES = np.random.default_rng(0).normal(size=(60, 4)).astype(np.float32)
LABELS = np.arange(60) % 3


def saved(model: Any, path: Path) -> dict[str, Any]:
    mlflow.xgboost.save_model(model, str(path))
    return dict(Model.load(str(path / "MLmodel")).flavors["xgboost"])


def classifier() -> XGBClassifier:
    return XGBClassifier(n_estimators=3, max_depth=2).fit(FEATURES, LABELS)


def test_loads_counts_and_format(tmp_path: Path) -> None:
    flavor = saved(classifier(), tmp_path / "m")
    loaded = XGBoostLoader().load(tmp_path / "m", flavor)
    assert loaded.file.num_feature == 4
    assert loaded.file.num_class == 3
    assert loaded.file.model_format == "ubj"
    assert loaded.file.path == tmp_path / "m" / "model.ubj"


def test_predict_matches_classifier(tmp_path: Path) -> None:
    model = classifier()
    loaded = XGBoostLoader().load(tmp_path / "m", saved(model, tmp_path / "m"))
    np.testing.assert_array_equal(
        loaded.predict(FEATURES[:5]), model.predict_proba(FEATURES[:5])
    )


def test_non_classifier_rejected(tmp_path: Path) -> None:
    model = XGBRegressor(n_estimators=2).fit(FEATURES, LABELS.astype(np.float32))
    with pytest.raises(UnsupportedFlavorError, match="XGBClassifier"):
        XGBoostLoader().load(tmp_path / "m", saved(model, tmp_path / "m"))


def test_unreadable_file_rejected(tmp_path: Path) -> None:
    flavor = saved(classifier(), tmp_path / "m")
    (tmp_path / "m" / "model.ubj").write_bytes(b"junk")
    with pytest.raises(UnsupportedModelFormatError):
        XGBoostLoader().load(tmp_path / "m", flavor)
