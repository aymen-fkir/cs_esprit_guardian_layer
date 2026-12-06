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
from guardian_layer.utils.config import (
    ComparisonGateSettings,
    MLflowSettings,
    TritonExportSettings,
)

MODEL = "guardian-short"
REF = CandidateRef(MODEL, "2")
OTHER = CandidateRef(MODEL, "1")
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
MAX_AGE = timedelta(hours=48)
TAGS = LifecycleTags.from_settings(
    MLflowSettings(), ComparisonGateSettings(), TritonExportSettings()
)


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
        (ApprovalStatus.APPROVED, True, timedelta(hours=1), False),
        (ApprovalStatus.DEPLOYABLE, True, timedelta(hours=1), False),
        (ApprovalStatus.PENDING, True, MAX_AGE + timedelta(seconds=1), False),
        (ApprovalStatus.REJECTED, True, timedelta(hours=1), False),
        (ApprovalStatus.EXPIRED, True, timedelta(hours=1), False),
        (ApprovalStatus.UNCHECKED, True, timedelta(hours=1), False),
        (ApprovalStatus.PENDING, False, timedelta(hours=1), False),
        (None, True, timedelta(hours=1), False),
    ],
)
def test_approval_check(
    status: ApprovalStatus | None, has_alias: bool, age: timedelta, eligible: bool
) -> None:
    registry, lifecycle = _lifecycle(status)
    registry.version_tags[(MODEL, REF.version)][TAGS.pending_since_tag] = (
        NOW - age
    ).isoformat()
    if has_alias:
        registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    result = lifecycle.approval_check(REF, NOW, MAX_AGE)
    assert result.eligible is eligible
    if not eligible:
        assert result.reason
    if status is None:
        assert TAGS.approval_tag in result.reason


def test_approval_check_pending_without_pending_since_is_not_eligible() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.PENDING)
    registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    result = lifecycle.approval_check(REF, NOW, MAX_AGE)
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


def _tag_order(registry: FakeRegistry) -> list[str]:
    return [call[3] for call in registry.calls if call[0] == "set_tag"]


@pytest.mark.parametrize("action", ["reject", "expire"])
def test_close_writes_reason_before_status(action: str) -> None:
    status = ApprovalStatus.UNCHECKED if action == "reject" else ApprovalStatus.PENDING
    registry, lifecycle = _lifecycle(status)
    getattr(lifecycle, action)(REF, "worse")
    order = _tag_order(registry)
    # a service watching the status must find the reason already written
    assert order.index(TAGS.rejection_reason_tag) < order.index(TAGS.approval_tag)
    assert order[-1] == TAGS.approval_tag


def test_naive_pending_since_is_refused() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.PENDING)
    registry.version_tags[(MODEL, REF.version)][TAGS.pending_since_tag] = (
        "2026-12-01T10:00:00"
    )
    with pytest.raises(UnknownStatusError, match="no timezone"):
        lifecycle.pending_since(REF)


def test_naive_pending_since_is_not_eligible() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.PENDING)
    registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    registry.version_tags[(MODEL, REF.version)][TAGS.pending_since_tag] = (
        "2026-12-01T10:00:00"
    )
    result = lifecycle.approval_check(REF, NOW, MAX_AGE)
    assert not result.eligible
    assert "no timezone" in result.reason


EXPORT_TAG = TritonExportSettings().export_tag


def _approved_holder(export: str | None) -> tuple[FakeRegistry, CandidateLifecycle]:
    registry, lifecycle = _lifecycle(ApprovalStatus.APPROVED)
    registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    if export is not None:
        registry.version_tags[(MODEL, REF.version)][EXPORT_TAG] = export
    return registry, lifecycle


def test_mark_deployable_needs_validated_export() -> None:
    registry, lifecycle = _approved_holder("validated")
    lifecycle.mark_deployable(REF)
    assert lifecycle.status(REF) is ApprovalStatus.DEPLOYABLE


@pytest.mark.parametrize("export", ["failed", None])
def test_mark_deployable_refuses_unvalidated_export(export: str | None) -> None:
    registry, lifecycle = _approved_holder(export)
    with pytest.raises(InvalidTransitionError, match=EXPORT_TAG):
        lifecycle.mark_deployable(REF)
    assert lifecycle.status(REF) is ApprovalStatus.APPROVED


def test_mark_deployable_refuses_non_holder() -> None:
    registry, lifecycle = _approved_holder("validated")
    registry.aliases[MODEL] = {TAGS.candidate_alias: OTHER.version}
    with pytest.raises(InvalidTransitionError, match=TAGS.candidate_alias):
        lifecycle.mark_deployable(REF)
    assert lifecycle.status(REF) is ApprovalStatus.APPROVED


def test_mark_deployable_refuses_pending() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.PENDING)
    registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    registry.version_tags[(MODEL, REF.version)][EXPORT_TAG] = "validated"
    with pytest.raises(InvalidTransitionError):
        lifecycle.mark_deployable(REF)


def test_mark_deployed_from_deployable() -> None:
    registry, lifecycle = _lifecycle(ApprovalStatus.DEPLOYABLE)
    lifecycle.mark_deployed(REF)
    assert lifecycle.status(REF) is ApprovalStatus.DEPLOYED


@pytest.mark.parametrize(
    "status", [ApprovalStatus.APPROVED, ApprovalStatus.PENDING, ApprovalStatus.DEPLOYED]
)
def test_mark_deployed_refuses_other_statuses(status: ApprovalStatus) -> None:
    _, lifecycle = _lifecycle(status)
    with pytest.raises(InvalidTransitionError):
        lifecycle.mark_deployed(REF)


@pytest.mark.parametrize(
    ("status", "has_alias", "deployable"),
    [
        (ApprovalStatus.DEPLOYABLE, True, True),
        (ApprovalStatus.DEPLOYABLE, False, False),
        (ApprovalStatus.APPROVED, True, False),
        (ApprovalStatus.PENDING, True, False),
        (ApprovalStatus.DEPLOYED, True, False),
        (None, True, False),
    ],
)
def test_deploy_check(
    status: ApprovalStatus | None, has_alias: bool, deployable: bool
) -> None:
    registry, lifecycle = _lifecycle(status)
    if has_alias:
        registry.aliases[MODEL] = {TAGS.candidate_alias: REF.version}
    result = lifecycle.deploy_check(REF)
    assert result.eligible is deployable
    assert result.reason
