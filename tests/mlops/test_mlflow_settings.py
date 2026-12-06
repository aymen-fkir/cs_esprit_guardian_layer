"""The `mlflow` settings group and the approval tag values (#138)."""

import pytest
from pydantic import ValidationError

from guardian_layer.models import ApprovalStatus
from guardian_layer.utils.config import MLflowSettings, get_settings


def test_shipped_yaml_matches_defaults() -> None:
    assert get_settings().mlflow == MLflowSettings()


def test_defaults_name_the_smoke_test_objects() -> None:
    settings = MLflowSettings()
    assert settings.experiment_name == "smoke-test"
    assert settings.model_name == "smoke-test-model"
    assert settings.alias == "smoke"
    assert settings.approval_tag == "approval_status"


def test_unknown_mlflow_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        MLflowSettings.model_validate({"extra_key": "x"})


def test_approval_values() -> None:
    assert [status.value for status in ApprovalStatus] == [
        "unchecked",
        "pending",
        "approved",
        "rejected",
        "expired",
        "deployable",
        "deployed",
    ]
