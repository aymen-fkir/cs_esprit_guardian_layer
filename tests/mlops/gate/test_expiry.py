from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from gate.fakes import FakeRegistry
from guardian_layer.mlops.gate.expiry import expire_candidates
from guardian_layer.mlops.gate.storage.lifecycle import (
    CandidateLifecycle,
    LifecycleTags,
)
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.utils.config import (
    ComparisonGateSettings,
    MLflowSettings,
    TritonExportSettings,
)

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
MAX_AGE = timedelta(hours=48)
GATE = ComparisonGateSettings()
TAGS = LifecycleTags.from_settings(MLflowSettings(), GATE, TritonExportSettings())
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
    return expire_candidates(
        lifecycle, registry, TAGS.approval_tag, models, NOW, MAX_AGE
    )


def _writes(registry: FakeRegistry) -> list[tuple[str, ...]]:
    return [call for call in registry.calls if call[0] != "search"]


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
    assert _writes(registry) == []


def test_keeps_approved_candidate() -> None:
    registry = _registry({"m": ("approved", timedelta(hours=100))})
    assert _expire(registry, ("m",)) == ()
    assert _writes(registry) == []


def test_no_candidate_is_noop() -> None:
    registry = FakeRegistry()
    assert _expire(registry, ("m",)) == ()


def test_bad_pending_since_skipped_others_expired() -> None:
    registry = _registry(
        {
            "bad": ("pending", timedelta(hours=100)),
            "good": ("pending", timedelta(hours=100)),
        }
    )
    # naive: the lifecycle refuses it, and the other model still expires
    registry.version_tags[("bad", "1")][TAGS.pending_since_tag] = "2026-12-01T10:00"
    assert _expire(registry, ("bad", "good")) == (CandidateRef("good", "1"),)
    assert registry.version_tags[("bad", "1")][TAGS.approval_tag] == "pending"


def test_expires_orphan_pending_version() -> None:
    # v1 holds the alias and is fresh; v3 is pending without it (a race or a manual
    # edit) and stale: only v3 expires
    registry = _registry({"m": ("pending", timedelta(hours=1))})
    registry.add_version(
        "m",
        "3",
        {
            TAGS.approval_tag: "pending",
            TAGS.pending_since_tag: (NOW - timedelta(hours=100)).isoformat(),
        },
    )
    assert _expire(registry, ("m",)) == (CandidateRef("m", "3"),)
    assert registry.version_tags[("m", "3")][TAGS.approval_tag] == "expired"
    assert registry.version_tags[("m", "1")][TAGS.approval_tag] == "pending"
    assert registry.aliases["m"] == {ALIAS: "1"}


class ApprovedAfterSearch(FakeRegistry):
    """A reviewer approves every pending version right after expiry's search."""

    def search_model_versions(self, filter_string: str) -> list[SimpleNamespace]:
        found = super().search_model_versions(filter_string)
        for version in found:
            self.version_tags[(version.name, version.version)][TAGS.approval_tag] = (
                "approved"
            )
        return found


def test_status_changed_after_search_is_skipped() -> None:
    registry = ApprovedAfterSearch()
    registry.add_version(
        "m",
        "1",
        {
            TAGS.approval_tag: "pending",
            TAGS.pending_since_tag: (NOW - timedelta(hours=100)).isoformat(),
        },
    )
    assert _expire(registry, ("m",)) == ()
    assert registry.version_tags[("m", "1")][TAGS.approval_tag] == "approved"
