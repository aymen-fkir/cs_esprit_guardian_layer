"""MLflow XGBoost model_format -> Triton FIL format registry (#144)."""

import pytest

from guardian_layer.mlops.triton.exceptions import UnsupportedModelFormatError
from guardian_layer.mlops.triton.pipeline.formats import triton_format


def test_registry_maps_ubj() -> None:
    fmt = triton_format("ubj")
    assert fmt.model_type == "xgboost_ubj"
    assert fmt.filename == "model.ubj"


def test_registry_maps_json() -> None:
    fmt = triton_format("json")
    assert fmt.model_type == "xgboost_json"
    assert fmt.filename == "model.json"


def test_unknown_format_raises() -> None:
    with pytest.raises(UnsupportedModelFormatError, match="deprecated"):
        triton_format("deprecated")
