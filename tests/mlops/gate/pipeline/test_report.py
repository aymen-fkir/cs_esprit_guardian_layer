from __future__ import annotations

from guardian_layer.mlops.gate.pipeline.report import render_table
from guardian_layer.mlops.gate.pipeline.rules import evaluate
from guardian_layer.mlops.gate.utils.schema import (
    CandidateRef,
    ComparisonResult,
    GateMetrics,
    GateThresholds,
    RuleContext,
)
from guardian_layer.utils.config import ComparisonGateSettings

REF = CandidateRef("guardian-short", "3")
THRESHOLDS = GateThresholds.from_settings(ComparisonGateSettings())
CANDIDATE = GateMetrics(f1_macro=0.81, fpr=0.04, model_size_mb=1.0)
PRODUCTION = GateMetrics(f1_macro=0.80, fpr=0.05, model_size_mb=1.0)


def _result(production: GateMetrics | None, note: str = "") -> ComparisonResult:
    return ComparisonResult(
        candidate=REF,
        production_version=None if production is None else "2",
        candidate_metrics=CANDIDATE,
        production_metrics=production,
        thresholds=THRESHOLDS,
        rules=evaluate(RuleContext(CANDIDATE, production, THRESHOLDS)),
        production_note=note,
    )


def test_table_first_model_shows_dash() -> None:
    table = render_table(_result(None))
    assert "| f1_macro | 0.8100 | - |" in table
    assert "**Verdict:** pass" in table


def test_table_shows_production_note() -> None:
    table = render_table(_result(PRODUCTION, note="used logged metrics"))
    assert "used logged metrics" in table


def test_table_shows_rejection_reason() -> None:
    worse = GateMetrics(f1_macro=0.5, fpr=0.05, model_size_mb=1.0)
    result = ComparisonResult(
        REF,
        "2",
        worse,
        PRODUCTION,
        THRESHOLDS,
        evaluate(RuleContext(worse, PRODUCTION, THRESHOLDS)),
    )
    table = render_table(result)
    assert "**Verdict:** fail" in table
    assert result.rejection_reason in table
