"""Expire versions left pending past `candidate_max_age_hours` (#142); run hourly.

Every pending version is checked, not only the `candidate` alias holder: a race or a
manual edit can leave a pending version without the alias, and it must expire too.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracking import MlflowClient

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.gate.client import RegistryClient
from guardian_layer.mlops.gate.exceptions import (
    InvalidTransitionError,
    UnknownStatusError,
)
from guardian_layer.mlops.gate.storage.lifecycle import (
    CandidateLifecycle,
    LifecycleTags,
)
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.mlops.horizons import HORIZONS
from guardian_layer.models.mlops import ApprovalStatus
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

# the rejection reason of a pending version whose pending_since can't be read: it
# can never be approved (can_approve refuses it), so it must not stay pending
INVALID_PENDING_SINCE = "invalid pending_since"
MISSING_CODE = ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


def pending_versions(
    client: RegistryClient, approval_tag: str, model_name: str
) -> tuple[CandidateRef, ...]:
    found = client.search_model_versions(
        f"name = '{model_name}' and tags.{approval_tag} = "
        f"'{ApprovalStatus.PENDING.value}'"
    )
    return tuple(CandidateRef(model_name, str(version.version)) for version in found)


def expire_candidates(
    lifecycle: CandidateLifecycle,
    client: RegistryClient,
    approval_tag: str,
    model_names: tuple[str, ...],
    now: datetime,
    max_age: timedelta,
) -> tuple[CandidateRef, ...]:
    expired: list[CandidateRef] = []
    for model_name in model_names:
        for ref in pending_versions(client, approval_tag, model_name):
            if expire_one(lifecycle, ref, now, max_age):
                expired.append(ref)
    return tuple(expired)


def stale_reason(
    lifecycle: CandidateLifecycle, ref: CandidateRef, now: datetime, max_age: timedelta
) -> str | None:
    """Why `ref` must expire, or None while it may still be reviewed."""
    try:
        since = lifecycle.pending_since(ref)
    except UnknownStatusError as error:
        logger.warning("expiring %s v%s: %s", ref.model_name, ref.version, error)
        return INVALID_PENDING_SINCE
    return ApprovalStatus.EXPIRED.value if now - since > max_age else None


def expire_one(
    lifecycle: CandidateLifecycle, ref: CandidateRef, now: datetime, max_age: timedelta
) -> bool:
    """Expire `ref` if it is stale; one bad or changed version never blocks the rest."""
    try:
        reason = stale_reason(lifecycle, ref, now, max_age)
        if reason is None:
            return False
        # re-checks the status: a version approved since the search is kept
        lifecycle.expire(ref, reason)
    except (UnknownStatusError, InvalidTransitionError) as error:
        logger.warning("skipping %s v%s: %s", ref.model_name, ref.version, error)
        return False
    except MlflowException as error:
        # deleted since the search; any other MLflow error fails the run
        if error.error_code != MISSING_CODE:
            raise
        logger.warning("skipping deleted %s v%s", ref.model_name, ref.version)
        return False
    return True


def expire_stale_candidates() -> tuple[CandidateRef, ...]:
    """Entry point for the hourly `expire_candidates` DAG task (training image)."""
    # the task runs with working_dir=/app, where secrets/ and config/ are mounted
    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("no project root above the current directory")
    configure_mlflow_authentication(root)
    settings = get_settings()
    gate = settings.comparison_gate
    client = MlflowClient()
    lifecycle = CandidateLifecycle(
        client,
        LifecycleTags.from_settings(settings.mlflow, gate, settings.triton_export),
    )
    expired = expire_candidates(
        lifecycle,
        client,
        settings.mlflow.approval_tag,
        tuple(horizon.model_name for horizon in HORIZONS.values()),
        datetime.now(UTC),
        timedelta(hours=gate.candidate_max_age_hours),
    )
    for ref in expired:
        logger.info("expired %s v%s", ref.model_name, ref.version)
    return expired
