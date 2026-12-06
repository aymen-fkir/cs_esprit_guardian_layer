"""Candidate lifecycle (#142): the status tag and the `candidate` alias move together.

Writes are ordered so a crash part-way never leaves an eligible version that the
gate did not finish checking, and so the status tag is always written last: anything
reacting to it finds the other tags already set. Promote sets the alias first;
reject and expire drop the alias, then write the reason, then the status.

After approval (#143), `mark_deployable` needs a validated Triton export (#144) and
`mark_deployed` is #145's; `can_approve` and `can_deploy` are their read-only checks.
"""

from __future__ import annotations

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
from guardian_layer.mlops.gate.utils.schema import (
    CandidateRef,
    Eligibility,
    LifecycleTags,
)
from guardian_layer.mlops.triton.schema import ExportStatus
from guardian_layer.models.mlops import ApprovalStatus
from guardian_layer.utils.config import (
    get_settings,
)

ALLOWED_TRANSITIONS: dict[ApprovalStatus, frozenset[ApprovalStatus]] = {
    ApprovalStatus.UNCHECKED: frozenset(
        {ApprovalStatus.PENDING, ApprovalStatus.REJECTED}
    ),
    ApprovalStatus.PENDING: frozenset(
        {ApprovalStatus.APPROVED, ApprovalStatus.REJECTED, ApprovalStatus.EXPIRED}
    ),
    ApprovalStatus.APPROVED: frozenset({ApprovalStatus.DEPLOYABLE}),
    ApprovalStatus.DEPLOYABLE: frozenset({ApprovalStatus.DEPLOYED}),
    # terminal here: replacing a deployed version belongs to #145
    ApprovalStatus.DEPLOYED: frozenset(),
    ApprovalStatus.REJECTED: frozenset(),
    ApprovalStatus.EXPIRED: frozenset(),
}

# codes MLflow answers with when no version holds an alias
MISSING_ALIAS_CODES = frozenset(
    ErrorCode.Name(code) for code in (INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST)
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
            since = datetime.fromisoformat(value)
        except ValueError as error:
            raise UnknownStatusError(
                f"{ref.model_name} v{ref.version} has invalid "
                f"{self._tags.pending_since_tag} {value!r}"
            ) from error
        # a naive time can't be compared with the aware `now`; it would crash expiry
        if since.tzinfo is None:
            raise UnknownStatusError(
                f"{ref.model_name} v{ref.version} {self._tags.pending_since_tag} "
                f"{value!r} has no timezone"
            )
        return since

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
        # the reason first: anything reacting to the status finds it already set
        self._set_tag(ref, self._tags.rejection_reason_tag, reason)
        self._set_tag(ref, self._tags.approval_tag, target.value)

    def _holds_candidate(self, ref: CandidateRef) -> bool:
        return self.holder(ref.model_name, self._tags.candidate_alias) == ref.version

    def mark_deployable(self, ref: CandidateRef) -> None:
        self._check(ref, ApprovalStatus.DEPLOYABLE)
        if not self._holds_candidate(ref):
            raise InvalidTransitionError(
                f"{ref.model_name} v{ref.version} does not hold the "
                f"{self._tags.candidate_alias} alias"
            )
        export = self._version_tags(ref).get(self._tags.export_tag)
        if export != ExportStatus.VALIDATED:
            raise InvalidTransitionError(
                f"{ref.model_name} v{ref.version} {self._tags.export_tag} is "
                f"{export!r}, not {ExportStatus.VALIDATED.value!r}"
            )
        self._set_tag(ref, self._tags.approval_tag, ApprovalStatus.DEPLOYABLE.value)

    def mark_deployed(self, ref: CandidateRef) -> None:
        self._check(ref, ApprovalStatus.DEPLOYED)
        self._set_tag(ref, self._tags.approval_tag, ApprovalStatus.DEPLOYED.value)

    def _status_check(
        self, ref: CandidateRef, wanted: ApprovalStatus
    ) -> Eligibility | None:
        """A refusal when `ref` is not `wanted` or lost the alias, else None."""
        try:
            status = self.status(ref)
        except UnknownStatusError as error:
            return Eligibility(False, str(error))
        if status is not wanted:
            return Eligibility(False, f"status is {status.value}")
        if not self._holds_candidate(ref):
            return Eligibility(
                False, f"does not hold the {self._tags.candidate_alias} alias"
            )
        return None

    def deploy_check(self, ref: CandidateRef) -> Eligibility:
        """Whether #145 may deploy `ref`; never raises a gate error."""
        refusal = self._status_check(ref, ApprovalStatus.DEPLOYABLE)
        return refusal or Eligibility(True, "deployable")

    def approval_check(
        self, ref: CandidateRef, now: datetime, max_age: timedelta
    ) -> Eligibility:
        """Whether #143 may approve `ref`; never raises a gate error."""
        refusal = self._status_check(ref, ApprovalStatus.PENDING)
        if refusal is not None:
            return refusal
        try:
            age = now - self.pending_since(ref)
        except UnknownStatusError as error:
            return Eligibility(False, str(error))
        if age > max_age:
            return Eligibility(False, f"pending for {age}, longer than {max_age}")
        return Eligibility(True, "pending review")


def load_lifecycle() -> CandidateLifecycle:
    settings = get_settings()
    return CandidateLifecycle(
        MlflowClient(),
        LifecycleTags.from_settings(
            settings.mlflow, settings.comparison_gate, settings.triton_export
        ),
    )


def can_approve(model_name: str, version: str) -> Eligibility:
    """The check #143 calls before approving a candidate."""
    hours = get_settings().comparison_gate.candidate_max_age_hours
    return load_lifecycle().approval_check(
        CandidateRef(model_name, version), datetime.now(UTC), timedelta(hours=hours)
    )


def can_deploy(model_name: str, version: str) -> Eligibility:
    """The check #145 calls before deploying a candidate."""
    return load_lifecycle().deploy_check(CandidateRef(model_name, version))
