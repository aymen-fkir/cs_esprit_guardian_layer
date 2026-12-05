from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta

from gate.fakes import FakeRegistry
from guardian_layer.mlops.gate.expiry import expire_candidates
from guardian_layer.mlops.gate.lifecycle import CandidateLifecycle, LifecycleTags
from guardian_layer.mlops.gate.schema import CandidateRef
from guardian_layer.utils.config import ComparisonGateSettings, MLflowSettings
from guardian_layer.utils.helpers import find_project_root

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
MAX_AGE = timedelta(hours=48)
GATE = ComparisonGateSettings()
TAGS = LifecycleTags.from_settings(MLflowSettings(), GATE)
ALIAS = GATE.candidate_alias


def _registry(models: dict[str, tuple[str, timedelta]]) -> FakeRegistry:
    """model -> (status of its candidate v1, age since pending_since)."""
    registry = FakeRegistry()
    for model, (status, age) in models.items():
        registry.add_version(
            model,
            "1",
            {
                TAGS.approval_tag: status,
                TAGS.pending_since_tag: (NOW - age).isoformat(),
            },
        )
        registry.aliases[model] = {ALIAS: "1"}
    return registry


def _expire(
    registry: FakeRegistry, models: tuple[str, ...]
) -> tuple[CandidateRef, ...]:
    lifecycle = CandidateLifecycle(registry, TAGS)
    return expire_candidates(lifecycle, ALIAS, models, NOW, MAX_AGE)


def test_expires_pending_after_48h() -> None:
    registry = _registry({"m": ("pending", MAX_AGE + timedelta(seconds=1))})
    assert _expire(registry, ("m",)) == (CandidateRef("m", "1"),)
    tags = registry.version_tags[("m", "1")]
    assert tags[TAGS.approval_tag] == "expired"
    assert tags[TAGS.rejection_reason_tag] == "expired"
    assert ALIAS not in registry.aliases["m"]


def test_keeps_pending_before_48h() -> None:
    registry = _registry({"m": ("pending", timedelta(hours=47, minutes=59))})
    assert _expire(registry, ("m",)) == ()
    assert registry.calls == []


def test_keeps_approved_candidate() -> None:
    registry = _registry({"m": ("approved", timedelta(hours=100))})
    assert _expire(registry, ("m",)) == ()
    assert registry.calls == []


def test_no_candidate_is_noop() -> None:
    registry = FakeRegistry()
    assert _expire(registry, ("m",)) == ()


def test_unknown_status_skipped_others_expired() -> None:
    registry = _registry(
        {
            "bad": ("maybe", timedelta(hours=100)),
            "good": ("pending", timedelta(hours=100)),
        }
    )
    assert _expire(registry, ("bad", "good")) == (CandidateRef("good", "1"),)
    assert registry.version_tags[("bad", "1")][TAGS.approval_tag] == "maybe"


def test_dag_file_declares_hourly_expiry() -> None:
    root = find_project_root()
    assert root is not None
    tree = ast.parse(
        (root / "infra/airflow/dags/expire_candidates.py").read_text("utf-8")
    )
    strings = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert {"@hourly", "expire_candidates"} <= strings
    # the docker task imports the library function: no command line (lead, PR #177)
    imports = {
        (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert ("guardian_layer.mlops.gate.expiry", "expire_stale_candidates") in imports
    assert "python" not in strings
