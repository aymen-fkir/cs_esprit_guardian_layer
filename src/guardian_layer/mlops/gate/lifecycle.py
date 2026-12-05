"""Candidate lifecycle (#142): the status tag and the `candidate` alias move together.

Writes are ordered so a crash part-way never leaves an eligible version that the
gate did not finish checking: promote sets the alias first and the `pending`
status last; reject and expire drop the alias first.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
from mlflow.tracking import MlflowClient

from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.exceptions import (
    InvalidTransitionError,
    UnknownStatusError,
)
from guardian_layer.mlops.gate.schema import CandidateRef, Eligibility
from guardian_layer.models.mlops import ApprovalStatus
from guardian_layer.utils.config import (
    ComparisonGateSettings,
    MLflowSettings,
    get_settings,
)

ALLOWED_TRANSITIONS: dict[ApprovalStatus, frozenset[ApprovalStatus]] = {
    ApprovalStatus.UNCHECKED: frozenset(
        {ApprovalStatus.PENDING, ApprovalStatus.REJECTED}
    ),
    ApprovalStatus.PENDING: frozenset(
        {ApprovalStatus.APPROVED, ApprovalStatus.REJECTED, ApprovalStatus.EXPIRED}
    ),
    # terminal here; #143/#145 own what follows approved
    ApprovalStatus.APPROVED: frozenset(),
    ApprovalStatus.REJECTED: frozenset(),
    ApprovalStatus.EXPIRED: frozenset(),
}

ELIGIBLE_STATUSES = frozenset({ApprovalStatus.PENDING, ApprovalStatus.APPROVED})
# codes MLflow answers with when no version holds an alias
MISSING_ALIAS_CODES = frozenset(
    ErrorCode.Name(code) for code in (INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST)
)


@dataclass(frozen=True, slots=True)
class LifecycleTags:
    approval_tag: str
    candidate_alias: str
    rejection_reason_tag: str
    pending_since_tag: str

    @classmethod
    def from_settings(
        cls, mlflow: MLflowSettings, gate: ComparisonGateSettings
    ) -> LifecycleTags:
        return cls(
            approval_tag=mlflow.approval_tag,
            candidate_alias=gate.candidate_alias,
            rejection_reason_tag=gate.rejection_reason_tag,
            pending_since_tag=gate.pending_since_tag,
        )


class CandidateLifecycle:
    def __init__(self, client: RegistryClient, tags: LifecycleTags) -> None:
        self._client = client
        self._tags = tags

    def _version_tags(self, ref: CandidateRef) -> dict[str, str]:
        return dict(self._client.get_model_version(ref.model_name, ref.version).tags)

    def status(self, ref: CandidateRef) -> ApprovalStatus:
        value = self._version_tags(ref).get(self._tags.approval_tag)
        if value is None:
            raise UnknownStatusError(
                f"{ref.model_name} v{ref.version} has no {self._tags.approval_tag} tag"
            )
        try:
            return ApprovalStatus(value)
        except ValueError as error:
            raise UnknownStatusError(
                f"{ref.model_name} v{ref.version} has unknown "
                f"{self._tags.approval_tag} {value!r}"
            ) from error

    def holder(self, model_name: str, alias: str) -> str | None:
        """Version holding `alias`, or None when no version holds it."""
        try:
            return str(
                self._client.get_model_version_by_alias(model_name, alias).version
            )
        except MlflowException as error:
            # a server or network failure is not "no holder": judging against no
            # production, or leaving the alias on a rejected version, would follow
            if error.error_code in MISSING_ALIAS_CODES:
                return None
            raise

    def pending_since(self, ref: CandidateRef) -> datetime:
        value = self._version_tags(ref).get(self._tags.pending_since_tag)
        if value is None:
            raise UnknownStatusError(
                f"{ref.model_name} v{ref.version} has no "
                f"{self._tags.pending_since_tag} tag"
            )
        try:
            return datetime.fromisoformat(value)
        except ValueError as error:
            raise UnknownStatusError(
                f"{ref.model_name} v{ref.version} has invalid "
                f"{self._tags.pending_since_tag} {value!r}"
            ) from error

    def _check(self, ref: CandidateRef, target: ApprovalStatus) -> None:
        current = self.status(ref)
        if target not in ALLOWED_TRANSITIONS[current]:
            raise InvalidTransitionError(
                f"{ref.model_name} v{ref.version}: {current.value} -> {target.value} "
                "is not allowed"
            )

    def _set_tag(self, ref: CandidateRef, key: str, value: str) -> None:
        self._client.set_model_version_tag(ref.model_name, ref.version, key, value)

    def promote(self, ref: CandidateRef, now: datetime) -> None:
        self._check(ref, ApprovalStatus.PENDING)
        # MLflow moves the alias off any other version
        self._client.set_registered_model_alias(
            ref.model_name, self._tags.candidate_alias, ref.version
        )
        self._set_tag(ref, self._tags.pending_since_tag, now.isoformat())
        self._set_tag(ref, self._tags.approval_tag, ApprovalStatus.PENDING.value)

    def reject(self, ref: CandidateRef, reason: str) -> None:
        self._close(ref, ApprovalStatus.REJECTED, reason)

    def expire(self, ref: CandidateRef, reason: str) -> None:
        self._close(ref, ApprovalStatus.EXPIRED, reason)

    def _close(self, ref: CandidateRef, target: ApprovalStatus, reason: str) -> None:
        self._check(ref, target)
        if self.holder(ref.model_name, self._tags.candidate_alias) == ref.version:
            self._client.delete_registered_model_alias(
                ref.model_name, self._tags.candidate_alias
            )
        self._set_tag(ref, self._tags.approval_tag, target.value)
        self._set_tag(ref, self._tags.rejection_reason_tag, reason)

    def eligibility(
        self, ref: CandidateRef, now: datetime, max_age: timedelta
    ) -> Eligibility:
        """Whether #143/#145 may approve or deploy `ref`; never raises a gate error."""
        try:
            status = self.status(ref)
        except UnknownStatusError as error:
            return Eligibility(False, str(error))
        if status not in ELIGIBLE_STATUSES:
            return Eligibility(False, f"status is {status.value}")
        if self.holder(ref.model_name, self._tags.candidate_alias) != ref.version:
            return Eligibility(
                False, f"does not hold the {self._tags.candidate_alias} alias"
            )
        if status is ApprovalStatus.APPROVED:
            return Eligibility(True, "approved")
        try:
            age = now - self.pending_since(ref)
        except UnknownStatusError as error:
            return Eligibility(False, str(error))
        if age > max_age:
            return Eligibility(False, f"pending for {age}, longer than {max_age}")
        return Eligibility(True, "pending review")


def is_eligible(model_name: str, version: str) -> Eligibility:
    """The one eligibility check #143 (approve) and #145 (deploy) call."""
    settings = get_settings()
    gate = settings.comparison_gate
    lifecycle = CandidateLifecycle(
        MlflowClient(), LifecycleTags.from_settings(settings.mlflow, gate)
    )
    return lifecycle.eligibility(
        CandidateRef(model_name, version),
        datetime.now(UTC),
        timedelta(hours=gate.candidate_max_age_hours),
    )
