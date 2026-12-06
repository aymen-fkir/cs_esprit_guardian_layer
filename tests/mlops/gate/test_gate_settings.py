"""The `comparison_gate` settings group (#142)."""

import pytest
from pydantic import ValidationError

from guardian_layer.mlops.gate.pipeline.rules import evaluate
from guardian_layer.mlops.gate.utils.schema import (
    GateMetrics,
    GateThresholds,
    RuleContext,
)
from guardian_layer.utils.config import ComparisonGateSettings, get_settings


def test_shipped_yaml_matches_defaults() -> None:
    assert get_settings().comparison_gate == ComparisonGateSettings()


def test_defaults_match_the_ticket() -> None:
    settings = ComparisonGateSettings()
    assert settings.max_f1_drop == 0.01
    assert settings.max_fpr_rise == 0.01
    assert settings.max_size_ratio == 1.2
    assert settings.candidate_max_age_hours == 48.0
    assert settings.candidate_alias == "candidate"
    assert settings.production_alias == "production"


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError):
        ComparisonGateSettings.model_validate({"extra_key": 1})


def test_nan_threshold_rejected() -> None:
    with pytest.raises(ValidationError):
        ComparisonGateSettings(max_f1_drop=float("nan"))


def test_threshold_change_needs_only_config() -> None:
    production = GateMetrics(f1_macro=0.80, fpr=0.05, model_size_mb=1.0)
    candidate = GateMetrics(f1_macro=0.76, fpr=0.05, model_size_mb=1.0)
    default = GateThresholds.from_settings(ComparisonGateSettings())
    looser = GateThresholds.from_settings(ComparisonGateSettings(max_f1_drop=0.05))

    assert not evaluate(RuleContext(candidate, production, default))[0].passed
    assert evaluate(RuleContext(candidate, production, looser))[0].passed
