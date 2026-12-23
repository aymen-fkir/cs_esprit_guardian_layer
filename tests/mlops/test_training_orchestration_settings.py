"""`training_orchestration` settings (#146)."""

import pytest
from pydantic import ValidationError

from guardian_layer.utils.config import TrainingOrchestrationSettings, get_settings


def test_shipped_yaml_matches_defaults() -> None:
    assert get_settings().training_orchestration == TrainingOrchestrationSettings()


def test_defaults_match_acceptance() -> None:
    settings = TrainingOrchestrationSettings()
    assert settings.retries == 3
    assert settings.retry_delay_seconds == 60.0
    assert settings.retry_exponential_backoff is True
    assert settings.short_schedule == "0 2 * * *"
    assert settings.long_schedule == "0 3 * * *"
    assert settings.labeler_download_attempts == 3


def test_labeler_needs_at_least_one_download_attempt() -> None:
    with pytest.raises(ValidationError):
        TrainingOrchestrationSettings(labeler_download_attempts=0)


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TrainingOrchestrationSettings.model_validate({"extra": 1})
