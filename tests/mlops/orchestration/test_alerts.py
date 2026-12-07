"""Orchestration alert helpers (#146)."""

from __future__ import annotations

import pytest

from guardian_layer.mlops.orchestration import alerts as alerts_mod


class FakeNotifier:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def send_plain(self, subject: str, body: str) -> None:
        self.calls.append((subject, body))


def test_alert_insufficient_data(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeNotifier()
    monkeypatch.setattr(alerts_mod, "_notifier", lambda root=None: fake)
    alerts_mod.alert_insufficient_data(
        horizon="short",
        model_name="short_window",
        detail="need 4:00:00, have 0:00:00",
        dag_id="train_short_models",
        run_id="manual",
    )
    assert fake.calls
    assert "insufficient data" in fake.calls[0][0]
    assert "short_window" in fake.calls[0][1]


def test_alert_task_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeNotifier()
    monkeypatch.setattr(alerts_mod, "_notifier", lambda root=None: fake)
    alerts_mod.alert_task_failure(
        dag_id="train_short_models",
        task_id="model.train_and_publish",
        run_id="manual",
        model_name="short_window",
        log_hint="logs-airflow-*",
        exception="boom",
    )
    assert "failed" in fake.calls[0][0]
    assert "boom" in fake.calls[0][1]
