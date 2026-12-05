from __future__ import annotations

import json

from gate.fakes import FakeRegistry
from guardian_layer.mlops.gate.artifacts import (
    attempt_folder,
    log_comparison,
    render_table,
)
from guardian_layer.mlops.gate.notify import review_link
from guardian_layer.mlops.gate.rules import evaluate
from guardian_layer.mlops.gate.schema import (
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


def test_comparison_json_round_trips() -> None:
    data = json.loads(json.dumps(_result(PRODUCTION).to_dict()))
    assert data["verdict"] == "pass"
    assert data["production_version"] == "2"
    assert [rule["rule"] for rule in data["rules"]] == [
        "f1_macro",
        "fpr",
        "model_size_mb",
    ]
    assert data["thresholds"]["max_size_ratio"] == THRESHOLDS.max_size_ratio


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


def test_review_link_uses_ui_url() -> None:
    assert (
        review_link("http://mlflow.example/", REF)
        == "http://mlflow.example/#/models/guardian-short/versions/3"
    )


def test_log_comparison_paths() -> None:
    registry = FakeRegistry()
    log_comparison(registry, "run-3", _result(PRODUCTION), "comparison/a1")
    assert registry.logged_dicts[("run-3", "comparison/a1/comparison.json")][
        "verdict"
    ] == ("pass")
    assert "| rule |" in registry.logged_texts[("run-3", "comparison/a1/comparison.md")]


def test_each_attempt_gets_its_own_folder() -> None:
    first, second = attempt_folder(), attempt_folder()
    assert first != second
    assert first.startswith("comparison/") and second.startswith("comparison/")
