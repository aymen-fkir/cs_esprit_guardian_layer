"""The `triton_export` settings group and the dataset store settings (#144)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from guardian_layer.mlops.exceptions import MissingDatasetError
from guardian_layer.utils.config import (
    DatasetStoreSettings,
    TritonExportSettings,
    get_settings,
)


def test_shipped_yaml_matches_defaults() -> None:
    assert get_settings().triton_export == TritonExportSettings()


def test_defaults_follow_the_spec() -> None:
    settings = TritonExportSettings()
    assert settings.validation_url == "http://triton-validate:8000"
    assert settings.max_batch_size == 1024
    assert settings.sample_rows == 1000
    assert settings.atol == 1e-5
    assert settings.export_tag == "triton_export"
    assert settings.sha_tag == "triton_export_sha256"


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TritonExportSettings.model_validate({"extra_key": "x"})


def test_storage_options_reads_secret_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    access, secret = tmp_path / "ak", tmp_path / "sk"
    access.write_text("ak\n", encoding="utf-8")
    secret.write_text("sk\n", encoding="utf-8")
    monkeypatch.setenv("MLFLOW_S3_ENDPOINT_URL", "https://example.test/s3")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    store = DatasetStoreSettings(access_key_file=access, secret_key_file=secret)
    options = store.storage_options()
    assert options["aws_access_key_id"] == "ak"
    assert options["aws_secret_access_key"] == "sk"
    assert options["aws_endpoint_url"] == "https://example.test/s3"
    assert options["aws_region"] == "eu-west-1"


def test_storage_options_without_endpoint_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLFLOW_S3_ENDPOINT_URL", raising=False)
    with pytest.raises(MissingDatasetError, match="MLFLOW_S3_ENDPOINT_URL"):
        DatasetStoreSettings().storage_options()
