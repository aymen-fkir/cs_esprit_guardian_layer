"""The triton_deploy and mlflow_webhook settings and the Supabase API env (#145)."""

import pytest
from pydantic import ValidationError

from guardian_layer.utils.config import (
    DeployEnvironmentSettings,
    MlflowWebhookSettings,
    SupabaseApiSettings,
    TritonDeploySettings,
    get_settings,
)


def env(names: list[str]) -> DeployEnvironmentSettings:
    return DeployEnvironmentSettings(
        triton_url="http://t:8000", repository_path="/r", model_names=names
    )


def test_yaml_loads_deploy_groups() -> None:
    s = get_settings()
    prod = s.triton_deploy.environments["production"]
    assert prod.triton_url == "http://triton:8000"
    assert prod.repository_path == "/triton/production"
    assert prod.bucket_prefix == ""
    assert prod.model_names == ["short_window", "long_window_24h"]
    staging = s.triton_deploy.environments["staging"]
    assert staging.bucket_prefix == "staging/"
    assert staging.model_names == ["staging_short_window"]
    assert s.mlflow_webhook.replay_window_s == 300
    assert s.mlflow_webhook.export_dag_id == "triton_export"


def test_shipped_yaml_matches_defaults() -> None:
    s = get_settings()
    assert s.triton_deploy == TritonDeploySettings()
    assert s.mlflow_webhook == MlflowWebhookSettings()


def test_model_in_both_environments_is_refused() -> None:
    with pytest.raises(ValidationError, match="short_window"):
        TritonDeploySettings(
            environments={
                "production": env(["short_window"]),
                "staging": env(["short_window"]),
            }
        )


def test_bucket_prefix_must_be_empty_or_end_with_slash() -> None:
    with pytest.raises(ValidationError):
        DeployEnvironmentSettings(
            triton_url="http://t:8000",
            repository_path="/r",
            bucket_prefix="staging",
            model_names=["m"],
        )


def test_model_names_must_be_unique_and_non_empty() -> None:
    with pytest.raises(ValidationError):
        env([])
    with pytest.raises(ValidationError):
        env(["m", "m"])


def test_unknown_environment_is_refused() -> None:
    with pytest.raises(ValidationError):
        TritonDeploySettings.model_validate({"environments": {"qa": env(["m"])}})


def test_supabase_api_settings_read_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABASE_URL", "https://x.supabase.co")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "pk")
    api = SupabaseApiSettings()
    assert api.url == "https://x.supabase.co"
    assert api.publishable_key == "pk"


def test_supabase_api_settings_missing_env_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValidationError):
        SupabaseApiSettings()
