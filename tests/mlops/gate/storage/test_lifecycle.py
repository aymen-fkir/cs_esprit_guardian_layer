from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR

from gate.fakes import FakeRegistry  # tests/mlops is on sys.path (gate is a package)
from guardian_layer.mlops.gate.exceptions import (
    InvalidTransitionError,
    UnknownStatusError,
)
from guardian_layer.mlops.gate.storage.lifecycle import (
    ALLOWED_TRANSITIONS,
    CandidateLifecycle,
    LifecycleTags,
)
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.models.mlops import ApprovalStatus
from guardian_layer.utils.config import ComparisonGateSettings, MLflowSettings

MODEL = "guardian-short"
REF = CandidateRef(MODEL, "2")
OTHER = CandidateRef(MODEL, "1")
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
MAX_AGE = timedelta(hours=48)
TAGS = LifecycleTags.from_settings(MLflowSettings(), ComparisonGateSettings())


def _lifecycle(
    status: ApprovalStatus | None,
) -> tuple[FakeRegistry, CandidateLifecycle]:
    registry = FakeRegistry()
    tags = {} if status is None else {TAGS.approval_tag: status.value}
    registry.add_version(MODEL, REF.version, tags)
    registry.add_version(MODEL, OTHER.version, {TAGS.approval_tag: "approved"})
    return registry, CandidateLifecycle(registry, TAGS)


def _disallowed() -> list[tuple[ApprovalStatus, ApprovalStatus]]:
    targets = (ApprovalStatus.PENDING, ApprovalStatus.REJECTED, ApprovalStatus.EXPIRED)
    return [
        (source, target)
        for source in ApprovalStatus
        for target in targets
        if target not in ALLOWED_TRANSITIONS[source]
    ]


def _move(lifecycle: CandidateLifecycle, target: ApprovalStatus) -> None:
    if target is ApprovalStatus.PENDING:
        lifecycle.promote(REF, NOW)
    elif target is ApprovalStatus.REJECTED:
        lifecycle.reject(REF, "worse")
    else:
        lifecycle.expire(REF, "superseded")


@pytest.mark.parametrize(("source", "target"), _disallowed())
def test_disallowed_transitions_raise(
    source: ApprovalStatus, target: ApprovalStatus
) -> None:
    registry, lifecycle = _lifecycle(source)
    before = dict(registry.version_tags[(MODEL, REF.version)])
    with pytest.raises(InvalidTransitionError):
        _move(lifecycle, target)
    assert registry.version_tags[(MODEL, REF.version)] == before
    assert registry.aliases.get(MODEL, {}) == {}


def test_promote_sets_pending_since_and_alias() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.UNCHECKED)
    lifecycle.promote(REF, NOW)
    tags = registry.version_tags[(MODEL, REF.version)]
    assert tags[TAGS.approval_tag] == "pending"
    assert tags[TAGS.pending_since_tag] == NOW.isoformat()
    assert registry.aliases[MODEL][TAGS.candidate_alias] == REF.version
    assert lifecycle.pending_since(REF) == NOW


def test_promote_writes_alias_before_status() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.UNCHECKED)
    lifecycle.promote(REF, NOW)
    kinds = [call[0] if call[0] != "set_tag" else call[3] for call in registry.calls]
    assert kinds.index("set_alias") < kinds.index(TAGS.approval_tag)
    assert kinds[-1] == TAGS.approval_tag


def test_promote_moves_alias_from_other_version() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.UNCHECKED)
    registry.aliases[MODEL] = {TAGS.candidate_alias: OTHER.version}
    lifecycle.promote(REF, NOW)
    assert registry.aliases[MODEL][TAGS.candidate_alias] == REF.version
    assert registry.version_tags[(MODEL, OTHER.version)] == {
        TAGS.approval_tag: "approved"
    }


@pytest.mark.parametrize(
    ("action", "expected"),
    [("reject", ApprovalStatus.REJECTED), ("expire", ApprovalStatus.EXPIRED)],
)
def test_reject_and_expire_remove_alias(action: str, expected: ApprovalStatus) -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.PENDING)
    registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    getattr(lifecycle, action)(REF, "why")
    tags = registry.version_tags[(MODEL, REF.version)]
    assert TAGS.candidate_alias not in registry.aliases[MODEL]
    assert tags[TAGS.approval_tag] == expected.value
    assert tags[TAGS.rejection_reason_tag] == "why"
    assert registry.calls[0][0] == "delete_alias"


def test_reject_leaves_other_holder_alone() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.UNCHECKED)
    registry.aliases[MODEL] = {TAGS.candidate_alias: OTHER.version}
    lifecycle.reject(REF, "worse")
    assert registry.aliases[MODEL][TAGS.candidate_alias] == OTHER.version


def test_status_missing_tag_raises_unknown_status() -> None:
    _, lifecycle = _lifecycle(None)
    with pytest.raises(UnknownStatusError):
        lifecycle.status(REF)


def test_status_invalid_tag_raises_unknown_status() -> None:
    registry, lifecycle = _lifecycle(None)
    registry.version_tags[(MODEL, REF.version)][TAGS.approval_tag] = "maybe"
    with pytest.raises(UnknownStatusError):
        lifecycle.status(REF)


def test_holder_is_none_without_alias() -> None:
    _, lifecycle = _lifecycle(ApprovalStatus.UNCHECKED)
    assert lifecycle.holder(MODEL, TAGS.candidate_alias) is None


@pytest.mark.parametrize(
    ("status", "has_alias", "age", "eligible"),
    [
        (ApprovalStatus.PENDING, True, timedelta(hours=1), True),
        (ApprovalStatus.APPROVED, True, timedelta(hours=100), True),
        (ApprovalStatus.PENDING, True, MAX_AGE + timedelta(seconds=1), False),
        (ApprovalStatus.REJECTED, True, timedelta(hours=1), False),
        (ApprovalStatus.EXPIRED, True, timedelta(hours=1), False),
        (ApprovalStatus.UNCHECKED, True, timedelta(hours=1), False),
        (ApprovalStatus.PENDING, False, timedelta(hours=1), False),
        (None, True, timedelta(hours=1), False),
    ],
)
def test_eligibility(
    status: ApprovalStatus | None, has_alias: bool, age: timedelta, eligible: bool
) -> None:
    registry, lifecycle = _lifecycle(status)
    registry.version_tags[(MODEL, REF.version)][TAGS.pending_since_tag] = (
        NOW - age
    ).isoformat()
    if has_alias:
        registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    result = lifecycle.eligibility(REF, NOW, MAX_AGE)
    assert result.eligible is eligible
    if not eligible:
        assert result.reason
    if status is None:
        assert TAGS.approval_tag in result.reason


def test_eligibility_pending_without_pending_since_is_not_eligible() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.PENDING)
    registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    result = lifecycle.eligibility(REF, NOW, MAX_AGE)
    assert not result.eligible
    assert TAGS.pending_since_tag in result.reason


def test_holder_reraises_server_errors() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.UNCHECKED)
    registry.alias_error = MlflowException("503 from the server", INTERNAL_ERROR)
    with pytest.raises(MlflowException):
        lifecycle.holder(MODEL, TAGS.candidate_alias)


def test_reject_on_server_error_writes_nothing() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.UNCHECKED)
    registry.alias_error = MlflowException("503 from the server", INTERNAL_ERROR)
    with pytest.raises(MlflowException):
        lifecycle.reject(REF, "worse")
    assert registry.version_tags[(MODEL, REF.version)][TAGS.approval_tag] == "unchecked"
