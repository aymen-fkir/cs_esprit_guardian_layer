"""Dataset build step for the training DAGs (#146)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder import InsufficientDataError, build_dataset
from guardian_layer.ai.dataset_builder.errors import EmptySplitError
from guardian_layer.ai.dataset_builder.storage import S3ObjectVerifier, S3Uploader
from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.gate.exceptions import NotificationError
from guardian_layer.mlops.orchestration.alerts import alert_insufficient_data
from guardian_layer.mlops.orchestration.labeler import labeler_source
from guardian_layer.mlops.provenance import airflow_context
from guardian_layer.storage.database import make_engine
from guardian_layer.storage.models import DatasetBuildArtifact
from guardian_layer.training.datasets.client import create_s3_client
from guardian_layer.training.datasets.config import load_s3_settings
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

logger = logging.getLogger(__name__)


def _as_utc(moment: datetime) -> datetime:
    return moment.astimezone(UTC) if moment.tzinfo else moment.replace(tzinfo=UTC)


def _s3_key(uri: str) -> str | None:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        return None
    key = parsed.path.lstrip("/")
    return key or None


def find_existing_artifact(
    engine: Engine,
    *,
    horizon: str,
    start_time: datetime,
    end_time: datetime,
) -> DatasetBuildArtifact | None:
    """Return the latest committed artifact inside ``(start_time, end_time]``."""
    lower = _as_utc(start_time)
    upper = _as_utc(end_time)
    stmt = (
        select(DatasetBuildArtifact)
        .where(
            DatasetBuildArtifact.horizon == horizon,
            DatasetBuildArtifact.time_end > lower,
            DatasetBuildArtifact.time_end <= upper,
        )
        .order_by(DatasetBuildArtifact.time_end.desc(), DatasetBuildArtifact.id.desc())
        .limit(1)
    )
    with Session(engine) as session:
        return session.scalars(stmt).first()


def run_dataset_build(
    *,
    horizon: str,
    model_name: str,
    end_time: datetime,
    start_time: datetime | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build (or reuse for reruns) a Parquet for ``horizon``.

    Rerunning the same logical day reuses the already-committed dataset artifact
    for ``(interval_start, end_time]`` instead of duplicating datasets or hitting
    ``InsufficientDataError`` against an already-advanced checkpoint.

    On insufficient coverage or a split left empty, emails reviewers (best-effort)
    and returns ``ok=False`` so the Airflow task skips without retries. Other errors
    propagate.
    """
    project = root or find_project_root(Path.cwd())
    if project is None:
        raise FileNotFoundError("no project root above the current directory")
    dag_id, run_id = airflow_context()
    engine = make_engine()
    client = create_s3_client(load_s3_settings(project))
    settings = get_settings()
    bucket = settings.dataset_builder.bucket
    verifier = S3ObjectVerifier(client, bucket)

    end_utc = _as_utc(end_time)
    interval_start = (
        _as_utc(start_time)
        if start_time is not None and _as_utc(start_time) < end_utc
        else end_utc - timedelta(days=1)
    )
    existing = find_existing_artifact(
        engine, horizon=horizon, start_time=interval_start, end_time=end_utc
    )
    if existing is not None:
        key = _s3_key(existing.uri)
        if key is not None and verifier.exists(path=key):
            row_count = sum(int(count) for count in existing.row_counts_split.values())
            return {
                "ok": True,
                "reused": True,
                "horizon": horizon,
                "model_name": model_name,
                "uri": existing.uri,
                "content_hash": existing.content_hash,
                "artifact_id": int(existing.id),
                "row_count": row_count,
                "time_end": _as_utc(existing.time_end).isoformat(),
            }

    # after the reuse check, so a rerun of a built day never contacts MLflow; no
    # production version raises NoProductionModelError and the task fails (#194)
    configure_mlflow_authentication(project)
    labeler = labeler_source(settings).labeler_for(model_name)
    try:
        result = build_dataset(
            horizon,  # type: ignore[arg-type]
            end_utc,
            engine=engine,
            uploader=S3Uploader(client, bucket),
            verifier=verifier,
            labeler=labeler,
        )
    except (InsufficientDataError, EmptySplitError) as error:
        try:
            alert_insufficient_data(
                horizon=horizon,
                model_name=model_name,
                detail=str(error),
                dag_id=dag_id,
                run_id=run_id,
                root=project,
            )
        except (NotificationError, FileNotFoundError, ValueError, OSError):
            logger.exception(
                "insufficient-data alert failed; continuing with skip for %s",
                model_name,
            )
        return {
            "ok": False,
            "reason": "insufficient_data",
            "horizon": horizon,
            "model_name": model_name,
            "detail": str(error),
        }
    return {
        "ok": True,
        "reused": False,
        "horizon": horizon,
        "model_name": model_name,
        "uri": result.uri,
        "content_hash": result.content_hash,
        "artifact_id": result.artifact_id,
        "row_count": result.row_count,
        "time_end": result.time_end.isoformat(),
    }
