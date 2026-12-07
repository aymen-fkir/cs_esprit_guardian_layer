"""Stdlib-only failure email for Airflow callbacks (#146).

Runs inside the Airflow image (no guardian_layer). SMTP settings come from
environment variables; password and recipients from secret files mounted on
the airflow service.
"""

from __future__ import annotations

import logging
import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def _recipients(path: str) -> list[str]:
    return [line.strip() for line in _read_text(path).splitlines() if line.strip()]


def _extract_model_name(payload: Any) -> str | None:
    if isinstance(payload, dict):
        name = payload.get("model_name")
        if isinstance(name, str) and name:
            return name
        nested = payload.get("model")
        if isinstance(nested, dict):
            nested_name = nested.get("model_name")
            if isinstance(nested_name, str) and nested_name:
                return nested_name
    return None


def _model_name_from_ti(ti: Any) -> str | None:
    """Resolve the model name for a failed mapped task instance.

    A failed task never pushes its own ``return_value``, so check the upstream
    ``model.build_dataset`` XCom for the same ``map_index``, then mapped task
    arguments (covers ``build_dataset`` itself failing), and finally ``ti``'s
    own XCom as a fallback.
    """
    map_index = getattr(ti, "map_index", -1)
    pull_kwargs: dict[str, Any] = {"key": "return_value"}
    if isinstance(map_index, int) and map_index >= 0:
        pull_kwargs["map_indexes"] = map_index

    for candidate_task_id in ("model.build_dataset", getattr(ti, "task_id", None)):
        if not candidate_task_id:
            continue
        try:
            payload = ti.xcom_pull(task_ids=candidate_task_id, **pull_kwargs)
        except TypeError:
            try:
                payload = ti.xcom_pull(task_ids=candidate_task_id, key="return_value")
            except Exception:  # noqa: BLE001 - callback must not raise
                payload = None
        except Exception:  # noqa: BLE001 - callback must not raise
            payload = None
        name = _extract_model_name(payload)
        if name:
            return name

    task = getattr(ti, "task", None)
    if task is not None:
        name = _extract_model_name(getattr(task, "op_kwargs", None))
        if name:
            return name
        for arg in getattr(task, "op_args", ()) or ():
            name = _extract_model_name(arg)
            if name:
                return name
    return None


def send_failure_alert(context: dict[str, Any]) -> None:
    """Airflow ``on_failure_callback``: one email after retries are exhausted."""
    ti = context.get("task_instance") or context.get("ti")
    # Guard against premature alerts if invoked while retries remain.
    if ti is not None and getattr(ti, "try_number", 1) < getattr(ti, "max_tries", 1):
        return

    password_file = os.environ.get("GUARDIAN_SMTP_PASSWORD_FILE", "")
    recipients_file = os.environ.get("GUARDIAN_ALERT_RECIPIENTS_FILE", "")
    if not password_file or not recipients_file:
        logger.warning("failure alert skipped: SMTP env paths are not set")
        return
    if not Path(password_file).is_file() or not Path(recipients_file).is_file():
        logger.warning(
            "failure alert skipped: missing SMTP secret files (%s, %s)",
            password_file,
            recipients_file,
        )
        return
    try:
        recipients = _recipients(recipients_file)
    except OSError:
        logger.exception("failure alert skipped: could not read recipients file")
        return
    if not recipients:
        logger.warning("failure alert skipped: no recipients in %s", recipients_file)
        return

    dag = context.get("dag")
    dag_id = getattr(dag, "dag_id", None) or context.get("dag_id", "unknown")
    task_id = getattr(ti, "task_id", None) or "unknown"
    run_id = context.get("run_id") or getattr(ti, "run_id", None) or "unknown"
    map_index = getattr(ti, "map_index", -1)
    log_url = getattr(ti, "log_url", None)
    exception = context.get("exception")
    log_hint = os.environ.get("GUARDIAN_OPENSEARCH_LOG_HINT", "logs-airflow-*")
    opensearch_url = os.environ.get("GUARDIAN_OPENSEARCH_DASHBOARD_URL", "").strip()
    model_name = _model_name_from_ti(ti) if ti is not None else None

    subject = f"[Guardian] {dag_id}.{task_id} failed"
    lines = [
        f"DAG: {dag_id}",
        f"Task: {task_id}",
        f"Run: {run_id}",
    ]
    if isinstance(map_index, int) and map_index >= 0:
        lines.append(f"Map index: {map_index}")
    if model_name:
        lines.append(f"Model: {model_name}")
    if log_url:
        lines.append(f"Airflow logs: {log_url}")
    else:
        lines.append(f"Airflow UI: task log for {task_id}")
    opensearch_line = (
        f"OpenSearch logs: {log_hint} "
        f"(filter dag_id={dag_id} run_id={run_id} task_id={task_id})"
    )
    if opensearch_url:
        opensearch_line = f"{opensearch_line} — {opensearch_url}"
    lines.append(opensearch_line)
    body = "\n".join(lines) + f"\n\n{exception}\n"

    host = os.environ.get("GUARDIAN_SMTP_HOST", "localhost")
    port = int(os.environ.get("GUARDIAN_SMTP_PORT", "587"))
    sender = os.environ.get("GUARDIAN_SMTP_SENDER", "guardian-mlops@example.com")
    username = os.environ.get("GUARDIAN_SMTP_USERNAME", sender)
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = ", ".join(recipients)
    message.set_content(body)
    try:
        with smtplib.SMTP(host, port) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(username, _read_text(password_file))
            smtp.send_message(message)
    except Exception:  # noqa: BLE001 - never fail the task from the callback
        logger.exception("failure alert email could not be sent")
