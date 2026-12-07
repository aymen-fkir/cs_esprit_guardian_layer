"""Unit tests for Airflow failure-alert callback (#146)."""

from __future__ import annotations

import importlib.util
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from guardian_layer.utils.helpers import find_project_root

ROOT = find_project_root(Path(__file__).parent)
assert ROOT is not None
ALERTS_PATH = ROOT / "infra" / "airflow" / "dags" / "training_alerts.py"


@pytest.fixture
def alerts(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "training_alerts_under_test", ALERTS_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeSmtp:
    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.messages: list[EmailMessage] = []
        self.logged_in: tuple[str, str] | None = None

    def __enter__(self) -> FakeSmtp:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def starttls(self, *, context: ssl.SSLContext | None = None) -> None:
        return None

    def login(self, user: str, password: str) -> None:
        self.logged_in = (user, password)

    def send_message(self, message: EmailMessage) -> None:
        self.messages.append(message)


def _context(
    *,
    try_number: int,
    max_tries: int,
    task_id: str = "model.train_and_publish",
    map_index: int = 0,
    log_url: str | None = "http://localhost:8080/dags/train_short_models/grid?tab=logs",
    xcom_by_task: dict[str, Any] | None = None,
    op_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    store = xcom_by_task or {}

    def xcom_pull(
        task_ids: str | None = None,
        key: str | None = None,
        map_indexes: int | None = None,
    ) -> Any:
        return store.get(task_ids) if task_ids is not None else None

    ti = SimpleNamespace(
        try_number=try_number,
        max_tries=max_tries,
        task_id=task_id,
        run_id="manual__1",
        map_index=map_index,
        log_url=log_url,
        task=SimpleNamespace(op_kwargs=op_kwargs or {}, op_args=()),
        xcom_pull=xcom_pull,
    )
    return {
        "dag": SimpleNamespace(dag_id="train_short_models"),
        "task_instance": ti,
        "run_id": "manual__1",
        "exception": RuntimeError("boom"),
    }


def test_skips_alert_while_retries_remain(
    alerts: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    password = tmp_path / "smtp_password.txt"
    recipients = tmp_path / "gate_reviewers.txt"
    password.write_text("pw\n", encoding="utf-8")
    recipients.write_text("ops@example.com\n", encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_SMTP_PASSWORD_FILE", str(password))
    monkeypatch.setenv("GUARDIAN_ALERT_RECIPIENTS_FILE", str(recipients))
    connections: list[FakeSmtp] = []

    def factory(host: str, port: int) -> FakeSmtp:
        conn = FakeSmtp(host, port)
        connections.append(conn)
        return conn

    monkeypatch.setattr(smtplib, "SMTP", factory)
    alerts.send_failure_alert(_context(try_number=2, max_tries=4))
    assert connections == []


def test_sends_on_final_try_with_upstream_model_name_and_log_url(
    alerts: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    password = tmp_path / "smtp_password.txt"
    recipients = tmp_path / "gate_reviewers.txt"
    password.write_text("pw\n", encoding="utf-8")
    recipients.write_text("ops@example.com\n", encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_SMTP_PASSWORD_FILE", str(password))
    monkeypatch.setenv("GUARDIAN_ALERT_RECIPIENTS_FILE", str(recipients))
    monkeypatch.setenv("GUARDIAN_SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("GUARDIAN_SMTP_PORT", "587")
    monkeypatch.setenv("GUARDIAN_SMTP_SENDER", "gate@example.com")
    monkeypatch.setenv("GUARDIAN_SMTP_USERNAME", "gate")
    connections: list[FakeSmtp] = []

    def factory(host: str, port: int) -> FakeSmtp:
        conn = FakeSmtp(host, port)
        connections.append(conn)
        return conn

    monkeypatch.setattr(smtplib, "SMTP", factory)
    # Failed task has no return_value; model_name comes from model.build_dataset XCom.
    alerts.send_failure_alert(
        _context(
            try_number=4,
            max_tries=3,
            xcom_by_task={"model.build_dataset": {"model_name": "short_window"}},
        )
    )
    assert len(connections) == 1
    assert len(connections[0].messages) == 1
    body = connections[0].messages[0].get_content()
    assert "Model: short_window" in body
    assert "Map index: 0" in body
    assert "http://localhost:8080/dags/train_short_models/grid?tab=logs" in body
    assert "train_short_models" in body


def test_resolves_model_name_from_op_kwargs_when_build_dataset_fails(
    alerts: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    password = tmp_path / "smtp_password.txt"
    recipients = tmp_path / "gate_reviewers.txt"
    password.write_text("pw\n", encoding="utf-8")
    recipients.write_text("ops@example.com\n", encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_SMTP_PASSWORD_FILE", str(password))
    monkeypatch.setenv("GUARDIAN_ALERT_RECIPIENTS_FILE", str(recipients))
    connections: list[FakeSmtp] = []

    def factory(host: str, port: int) -> FakeSmtp:
        conn = FakeSmtp(host, port)
        connections.append(conn)
        return conn

    monkeypatch.setattr(smtplib, "SMTP", factory)
    alerts.send_failure_alert(
        _context(
            try_number=4,
            max_tries=3,
            task_id="model.build_dataset",
            op_kwargs={"model": {"horizon": "long", "model_name": "long_window_24h"}},
        )
    )
    body = connections[0].messages[0].get_content()
    assert "Model: long_window_24h" in body


def test_smtp_failure_does_not_raise(
    alerts: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    password = tmp_path / "smtp_password.txt"
    recipients = tmp_path / "gate_reviewers.txt"
    password.write_text("pw\n", encoding="utf-8")
    recipients.write_text("ops@example.com\n", encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_SMTP_PASSWORD_FILE", str(password))
    monkeypatch.setenv("GUARDIAN_ALERT_RECIPIENTS_FILE", str(recipients))

    def boom(host: str, port: int) -> FakeSmtp:
        raise OSError("connection refused")

    monkeypatch.setattr(smtplib, "SMTP", boom)
    alerts.send_failure_alert(_context(try_number=4, max_tries=4))
