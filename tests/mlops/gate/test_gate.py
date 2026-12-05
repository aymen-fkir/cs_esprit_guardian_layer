from __future__ import annotations

import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gate.fakes import FakeRegistry
from guardian_layer.mlops.gate import __main__ as cli
from guardian_layer.mlops.gate.exceptions import (
    DatasetMismatchError,
    GateInputError,
    NotificationError,
    ProductionScoringError,
)
from guardian_layer.mlops.gate.gate import ComparisonGate, GateDependencies
from guardian_layer.mlops.gate.lifecycle import CandidateLifecycle, LifecycleTags
from guardian_layer.mlops.gate.schema import (
    CandidateRef,
    GateMetrics,
    GateThresholds,
)
from guardian_layer.models.mlops import ApprovalStatus
from guardian_layer.utils.config import ComparisonGateSettings, MLflowSettings

MODEL = "guardian-short"
NEW = CandidateRef(MODEL, "3")
OLD = CandidateRef(MODEL, "2")
PROD = CandidateRef(MODEL, "1")
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
GATE = ComparisonGateSettings()
TAGS = LifecycleTags.from_settings(MLflowSettings(), GATE)
GOOD = {"f1_macro": 0.80, "fpr": 0.05, "model_size_mb": 1.0}
PROD_SCORE = GateMetrics(f1_macro=0.80, fpr=0.05, model_size_mb=1.0)
JSON = ("run-3", "comparison/comparison.json")


class FakeScorer:
    def __init__(self, result: GateMetrics | Exception = PROD_SCORE) -> None:
        self.result = result
        self.calls: list[tuple[CandidateRef, str, str]] = []

    def metrics(self, production: CandidateRef, uri: str, digest: str) -> GateMetrics:
        self.calls.append((production, uri, digest))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeNotifier:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.sent: list[tuple[CandidateRef, str, str]] = []

    def send_candidate_ready(self, ref: CandidateRef, table: str, link: str) -> None:
        if self.fail:
            raise NotificationError("smtp down")
        self.sent.append((ref, table, link))


class World:
    def __init__(
        self,
        candidate_metrics: dict[str, float] = GOOD,
        production: bool = True,
        scorer: FakeScorer | None = None,
        notifier: FakeNotifier | None = None,
    ) -> None:
        self.registry = FakeRegistry()
        self.registry.add_version(
            MODEL, NEW.version, {TAGS.approval_tag: "unchecked"}, "run-3"
        )
        self.registry.run_metrics["run-3"] = dict(candidate_metrics)
        self.registry.run_tags["run-3"] = {
            "dataset_uri": "s3://d/x.parquet",
            "dataset_hash": "h",
        }
        if production:
            self.registry.add_version(
                MODEL, PROD.version, {TAGS.approval_tag: "approved"}, "run-1"
            )
            self.registry.run_metrics["run-1"] = {
                "f1_macro": 0.70,
                "fpr": 0.20,
                "model_size_mb": 1.0,
            }
            self.registry.aliases[MODEL] = {GATE.production_alias: PROD.version}
        self.scorer = scorer or FakeScorer()
        self.notifier = notifier or FakeNotifier()
        deps = GateDependencies(
            client=self.registry,
            lifecycle=CandidateLifecycle(self.registry, TAGS),
            scorer=self.scorer,  # type: ignore[arg-type]
            notifier=self.notifier,  # type: ignore[arg-type]
            thresholds=GateThresholds.from_settings(GATE),
            production_alias=GATE.production_alias,
            candidate_alias=GATE.candidate_alias,
            notified_tag=GATE.notified_tag,
            superseded_by_tag=GATE.superseded_by_tag,
            ui_url="http://mlflow.example",
        )
        self.gate = ComparisonGate(deps)

    def tags(self, ref: CandidateRef) -> dict[str, str]:
        return self.registry.version_tags[(MODEL, ref.version)]

    def candidate_holder(self) -> str | None:
        return self.registry.aliases.get(MODEL, {}).get(GATE.candidate_alias)

    def add_old_candidate(self, status: str) -> None:
        self.registry.add_version(
            MODEL, OLD.version, {TAGS.approval_tag: status}, "run-2"
        )
        self.registry.aliases.setdefault(MODEL, {})[GATE.candidate_alias] = OLD.version


def test_first_model_pass() -> None:
    world = World(production=False)
    assert world.gate.run(NEW, NOW) is ApprovalStatus.PENDING
    tags = world.tags(NEW)
    assert tags[TAGS.approval_tag] == "pending"
    assert tags[TAGS.pending_since_tag] == NOW.isoformat()
    assert tags[GATE.notified_tag] == NOW.isoformat()
    assert world.candidate_holder() == NEW.version
    assert len(world.notifier.sent) == 1
    assert world.notifier.sent[0][2].endswith("/#/models/guardian-short/versions/3")
    assert world.registry.logged_dicts[JSON]["production_version"] is None
    assert world.scorer.calls == []


def test_pass_against_production() -> None:
    world = World()
    assert world.gate.run(NEW, NOW) is ApprovalStatus.PENDING
    assert world.scorer.calls == [(PROD, "s3://d/x.parquet", "h")]
    assert world.registry.logged_dicts[JSON]["production_version"] == PROD.version


@pytest.mark.parametrize(
    ("metrics", "rule"),
    [
        ({**GOOD, "f1_macro": 0.75}, "f1_macro"),
        ({**GOOD, "fpr": 0.10}, "fpr"),
        ({**GOOD, "model_size_mb": 1.5}, "model_size_mb"),
    ],
)
def test_each_rule_failure_rejects(metrics: dict[str, float], rule: str) -> None:
    world = World(candidate_metrics=metrics)
    assert world.gate.run(NEW, NOW) is ApprovalStatus.REJECTED
    tags = world.tags(NEW)
    assert tags[TAGS.approval_tag] == "rejected"
    assert rule in tags[TAGS.rejection_reason_tag]
    assert world.candidate_holder() is None
    assert world.notifier.sent == []
    assert world.registry.logged_dicts[JSON]["verdict"] == "fail"


def test_rejected_version_holding_alias_loses_it() -> None:
    world = World(candidate_metrics={**GOOD, "f1_macro": 0.1})
    world.registry.aliases[MODEL][GATE.candidate_alias] = NEW.version
    assert world.gate.run(NEW, NOW) is ApprovalStatus.REJECTED
    assert world.candidate_holder() is None


def test_pass_supersedes_old_candidate() -> None:
    world = World()
    world.add_old_candidate("pending")
    world.gate.run(NEW, NOW)
    assert world.tags(OLD)[TAGS.approval_tag] == "expired"
    assert world.tags(OLD)[TAGS.rejection_reason_tag] == "superseded"
    assert world.candidate_holder() == NEW.version


def test_pass_with_approved_old_candidate_keeps_its_status() -> None:
    world = World()
    world.add_old_candidate("approved")
    assert world.gate.run(NEW, NOW) is ApprovalStatus.PENDING
    old = world.tags(OLD)
    assert old[TAGS.approval_tag] == "approved"
    assert TAGS.rejection_reason_tag not in old
    assert old[GATE.superseded_by_tag] == NEW.version
    assert world.candidate_holder() == NEW.version


def test_unloadable_production_falls_back_to_logged_metrics() -> None:
    world = World(scorer=FakeScorer(ProductionScoringError("features changed")))
    assert world.gate.run(NEW, NOW) is ApprovalStatus.PENDING  # logged prod is worse
    data = world.registry.logged_dicts[JSON]
    assert "features changed" in data["production_note"]
    assert data["production_metrics"]["fpr"] == 0.20


def test_bad_dataset_stops_gate() -> None:
    world = World(scorer=FakeScorer(DatasetMismatchError("hash")))
    with pytest.raises(DatasetMismatchError):
        world.gate.run(NEW, NOW)
    assert world.tags(NEW)[TAGS.approval_tag] == "unchecked"
    assert world.registry.logged_dicts == {}


@pytest.mark.parametrize(
    "tags",
    [
        {TAGS.approval_tag: "pending", GATE.notified_tag: "2026-12-03T00:00:00+00:00"},
        {TAGS.approval_tag: "rejected"},
        {TAGS.approval_tag: "approved"},
        {TAGS.approval_tag: "expired"},
    ],
)
def test_rerun_on_decided_version_changes_nothing(tags: dict[str, str]) -> None:
    world = World()
    world.registry.version_tags[(MODEL, NEW.version)] = dict(tags)
    status = world.gate.run(NEW, NOW)
    assert status.value == tags[TAGS.approval_tag]
    assert world.registry.calls == []
    assert world.notifier.sent == []


def test_rerun_resends_missing_email() -> None:
    world = World()
    world.registry.version_tags[(MODEL, NEW.version)] = {TAGS.approval_tag: "pending"}
    world.registry.logged_texts[("run-3", "comparison/comparison.md")] = "STORED TABLE"
    assert world.gate.run(NEW, NOW) is ApprovalStatus.PENDING
    # the comparison the first run logged, not one rebuilt without production
    assert [table for _, table, _ in world.notifier.sent] == ["STORED TABLE"]
    assert world.registry.calls == [
        ("set_tag", MODEL, NEW.version, GATE.notified_tag, NOW.isoformat())
    ]


@pytest.mark.parametrize(
    "metrics",
    [{"fpr": 0.05, "model_size_mb": 1.0}, {**GOOD, "f1_macro": math.nan}],
)
def test_bad_candidate_metric_leaves_unchecked(metrics: dict[str, float]) -> None:
    world = World(candidate_metrics=metrics)
    with pytest.raises(GateInputError):
        world.gate.run(NEW, NOW)
    assert world.tags(NEW)[TAGS.approval_tag] == "unchecked"
    assert world.registry.logged_dicts == {}


def test_missing_dataset_tag_leaves_unchecked() -> None:
    world = World()
    del world.registry.run_tags["run-3"]["dataset_hash"]
    with pytest.raises(GateInputError):
        world.gate.run(NEW, NOW)
    assert world.tags(NEW)[TAGS.approval_tag] == "unchecked"


def test_first_email_body_is_the_logged_table() -> None:
    world = World()
    world.gate.run(NEW, NOW)
    logged = world.registry.logged_texts[("run-3", "comparison/comparison.md")]
    assert world.notifier.sent[0][1] == logged


def test_email_failure_keeps_pass() -> None:
    world = World(notifier=FakeNotifier(fail=True))
    with pytest.raises(NotificationError):
        world.gate.run(NEW, NOW)
    tags = world.tags(NEW)
    assert tags[TAGS.approval_tag] == "pending"
    assert GATE.notified_tag not in tags
    assert world.candidate_holder() == NEW.version


def _fake_run_gate(model_name: str, version: str, root: Path) -> ApprovalStatus:
    return ApprovalStatus.REJECTED


def test_cli_prints_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "run_gate", _fake_run_gate)
    monkeypatch.setattr(sys, "argv", ["gate", MODEL, "3"])
    assert cli.main() == 0
    assert capsys.readouterr().out.strip() == "guardian-short v3: rejected"
