"""Comparison rules of the #142 gate, on synthetic metrics."""

import pytest
from pydantic import ValidationError

from guardian_layer.mlops.gate.pipeline.rules import RULE_REGISTRY, evaluate
from guardian_layer.mlops.gate.utils.schema import (
    CandidateRef,
    ComparisonResult,
    GateMetrics,
    GateThresholds,
    RuleContext,
)
from guardian_layer.utils.config import ComparisonGateSettings

PRODUCTION = GateMetrics(f1_macro=0.80, fpr=0.05, model_size_mb=1.0)
THRESHOLDS = GateThresholds.from_settings(ComparisonGateSettings())


def _failed(candidate: GateMetrics, production: GateMetrics | None) -> set[str]:
    results = evaluate(RuleContext(candidate, production, THRESHOLDS))
    return {result.rule for result in results if not result.passed}


def test_registry_holds_the_three_rules() -> None:
    assert set(RULE_REGISTRY) == {"f1_macro", "fpr", "model_size_mb"}


def test_all_rules_pass() -> None:
    # size 1.2 sits exactly on the 1.2x limit: limits are inclusive
    candidate = GateMetrics(f1_macro=0.795, fpr=0.055, model_size_mb=1.2)
    assert _failed(candidate, PRODUCTION) == set()


def test_f1_drop_fails() -> None:
    candidate = GateMetrics(f1_macro=0.785, fpr=0.05, model_size_mb=1.0)
    assert _failed(candidate, PRODUCTION) == {"f1_macro"}


def test_fpr_rise_fails() -> None:
    candidate = GateMetrics(f1_macro=0.80, fpr=0.065, model_size_mb=1.0)
    assert _failed(candidate, PRODUCTION) == {"fpr"}


def test_size_growth_fails() -> None:
    candidate = GateMetrics(f1_macro=0.80, fpr=0.05, model_size_mb=1.25)
    assert _failed(candidate, PRODUCTION) == {"model_size_mb"}


def test_first_model_pass() -> None:
    candidate = GateMetrics(f1_macro=0.5, fpr=0.1, model_size_mb=50.0)
    assert _failed(candidate, None) == set()


@pytest.mark.parametrize(
    ("candidate", "rule"),
    [
        (GateMetrics(f1_macro=0.49, fpr=0.05, model_size_mb=1.0), "f1_macro"),
        (GateMetrics(f1_macro=0.8, fpr=0.11, model_size_mb=1.0), "fpr"),
        (GateMetrics(f1_macro=0.8, fpr=0.05, model_size_mb=50.5), "model_size_mb"),
    ],
)
def test_first_model_each_rule_fails(candidate: GateMetrics, rule: str) -> None:
    assert _failed(candidate, None) == {rule}


def test_all_failures_reported() -> None:
    candidate = GateMetrics(f1_macro=0.5, fpr=0.5, model_size_mb=9.0)
    result = ComparisonResult(
        candidate=CandidateRef("short_window", "3"),
        production_version="2",
        candidate_metrics=candidate,
        production_metrics=PRODUCTION,
        thresholds=THRESHOLDS,
        rules=evaluate(RuleContext(candidate, PRODUCTION, THRESHOLDS)),
    )
    assert not result.passed
    for rule in ("f1_macro", "fpr", "model_size_mb"):
        assert rule in result.rejection_reason


def test_passing_result_has_no_reason() -> None:
    candidate = GateMetrics(f1_macro=0.8, fpr=0.05, model_size_mb=1.0)
    result = ComparisonResult(
        candidate=CandidateRef("short_window", "3"),
        production_version=None,
        candidate_metrics=candidate,
        production_metrics=None,
        thresholds=THRESHOLDS,
        rules=evaluate(RuleContext(candidate, None, THRESHOLDS)),
    )
    assert result.passed
    assert result.rejection_reason == ""


def test_metrics_reject_nan() -> None:
    with pytest.raises(ValidationError):
        GateMetrics(f1_macro=float("nan"), fpr=0.0, model_size_mb=1.0)
