"""The `triton_export` settings group (#144)."""

import pytest
from pydantic import ValidationError

from guardian_layer.utils.config import TritonExportSettings, get_settings


def test_shipped_yaml_matches_defaults() -> None:
    assert get_settings().triton_export == TritonExportSettings()


def test_defaults_follow_the_spec() -> None:
    settings = TritonExportSettings()
    assert settings.validation_url == "http://triton-validate:8000"
    assert settings.max_batch_size == 1024
    assert settings.sample_rows == 1000
    assert settings.atol == 1e-5
    assert settings.export_tag == "triton_export"
    assert settings.artifact_path_tag == "triton_export_path"
    assert settings.sha_tag == "triton_export_sha256"
    assert settings.exporter_name == "fil"


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TritonExportSettings.model_validate({"extra_key": "x"})
