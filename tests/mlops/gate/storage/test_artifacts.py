from __future__ import annotations

import json

from gate.fakes import FakeRegistry
from guardian_layer.mlops.gate.pipeline.rules import evaluate
from guardian_layer.mlops.gate.storage.artifacts import (
    attempt_folder,
    log_comparison,
)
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
