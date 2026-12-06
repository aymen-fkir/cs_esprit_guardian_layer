"""Expire candidates left pending past `candidate_max_age_hours` (#142); run hourly."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from mlflow.tracking import MlflowClient

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.gate.exceptions import UnknownStatusError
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


def _stale(
    lifecycle: CandidateLifecycle, ref: CandidateRef, now: datetime, max_age: timedelta
) -> bool:
    if lifecycle.status(ref) is not ApprovalStatus.PENDING:
        return False  # approved candidates never expire here
    return now - lifecycle.pending_since(ref) > max_age


def expire_candidates(
    lifecycle: CandidateLifecycle,
    candidate_alias: str,
    model_names: tuple[str, ...],
    now: datetime,
    max_age: timedelta,
) -> tuple[CandidateRef, ...]:
    expired: list[CandidateRef] = []
    for model_name in model_names:
        version = lifecycle.holder(model_name, candidate_alias)
        if version is None:
            continue
        ref = CandidateRef(model_name, version)
        try:
            if not _stale(lifecycle, ref, now, max_age):
                continue
        except UnknownStatusError as error:  # one bad version must not block the rest
            logger.warning("skipping %s v%s: %s", model_name, version, error)
            continue
        lifecycle.expire(ref, "expired")
        expired.append(ref)
    return tuple(expired)


def expire_stale_candidates() -> tuple[CandidateRef, ...]:
    """Entry point for the hourly `expire_candidates` DAG task (training image)."""
    # the task runs with working_dir=/app, where secrets/ and config/ are mounted
    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("no project root above the current directory")
    configure_mlflow_authentication(root)
    settings = get_settings()
    gate = settings.comparison_gate
    lifecycle = CandidateLifecycle(
        MlflowClient(), LifecycleTags.from_settings(settings.mlflow, gate)
    )
    expired = expire_candidates(
        lifecycle,
        gate.candidate_alias,
        tuple(horizon.model_name for horizon in HORIZONS.values()),
        datetime.now(UTC),
        timedelta(hours=gate.candidate_max_age_hours),
    )
    for ref in expired:
        logger.info("expired %s v%s", ref.model_name, ref.version)
    return expired
