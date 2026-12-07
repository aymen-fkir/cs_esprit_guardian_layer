"""Email alerts for training orchestration failures and skips (#146)."""

from __future__ import annotations

from pathlib import Path

from guardian_layer.mlops.gate.notify import (
    PASSWORD_FILE,
    REVIEWERS_FILE,
    EmailNotifier,
    load_email_notifier,
)
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root


def _notifier(root: Path | None = None) -> EmailNotifier:
    project = root or find_project_root(Path.cwd())
    if project is None:
        raise FileNotFoundError("no project root above the current directory")
    return load_email_notifier(project, get_settings().comparison_gate)


def alert_insufficient_data(
    *,
    horizon: str,
    model_name: str,
    detail: str,
    dag_id: str,
    run_id: str,
    root: Path | None = None,
) -> None:
    """Email reviewers that a model was skipped for insufficient coverage."""
    _notifier(root).send_plain(
        f"[Guardian] {model_name}: insufficient data (skipped)",
        (
            f"Horizon: {horizon}\n"
            f"Model: {model_name}\n"
            f"DAG: {dag_id}\n"
            f"Run: {run_id}\n\n"
            f"{detail}\n"
        ),
    )


def alert_task_failure(
    *,
    dag_id: str,
    task_id: str,
    run_id: str,
    model_name: str | None,
    log_hint: str,
    exception: str,
    root: Path | None = None,
) -> None:
    """Email reviewers after retries are exhausted."""
    model_line = f"Model: {model_name}\n" if model_name else ""
    _notifier(root).send_plain(
        f"[Guardian] {dag_id}.{task_id} failed",
        (
            f"DAG: {dag_id}\n"
            f"Task: {task_id}\n"
            f"Run: {run_id}\n"
            f"{model_line}"
            f"OpenSearch logs: {log_hint} (filter dag_id={dag_id} run_id={run_id})\n"
            f"Airflow UI: task log for {task_id}\n\n"
            f"{exception}\n"
        ),
    )


def smtp_secret_names() -> tuple[str, str]:
    """Secret file names staged for training containers."""
    return PASSWORD_FILE, REVIEWERS_FILE
