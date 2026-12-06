from __future__ import annotations

import ssl
import time
from collections.abc import Callable
from email.message import EmailMessage
from pathlib import Path

import pytest

from guardian_layer.mlops.gate.exceptions import NotificationError
from guardian_layer.mlops.gate.notify import EmailNotifier, load_email_notifier
from guardian_layer.mlops.gate.pipeline.rules import evaluate
from guardian_layer.mlops.gate.storage.artifacts import render_table
from guardian_layer.mlops.gate.utils.schema import (
    CandidateRef,
    ComparisonResult,
    GateMetrics,
    GateThresholds,
    RuleContext,
)
from guardian_layer.utils.config import ComparisonGateSettings

REF = CandidateRef("guardian-short", "3")
METRICS = GateMetrics(f1_macro=0.8, fpr=0.05, model_size_mb=1.0)
THRESHOLDS = GateThresholds.from_settings(ComparisonGateSettings())
RESULT = ComparisonResult(
    REF,
    None,
    METRICS,
    None,
    THRESHOLDS,
    evaluate(RuleContext(METRICS, None, THRESHOLDS)),
)
LINK = "http://mlflow.example/#/models/guardian-short/versions/3"
TABLE = render_table(RESULT)


class FakeSmtp:
    def __init__(self, host: str, port: int) -> None:
        self.events: list[str] = [f"connect {host}:{port}"]
        self.messages: list[EmailMessage] = []
        self.tls_context: ssl.SSLContext | None = None

    def __enter__(self) -> FakeSmtp:
        return self

    def __exit__(self, *args: object) -> None:
        self.events.append("quit")

    def starttls(self, *, context: ssl.SSLContext | None = None) -> None:
        self.events.append("starttls")
        self.tls_context = context

    def login(self, user: str, password: str) -> None:
        self.events.append(f"login {user}")

    def send_message(self, message: EmailMessage) -> None:
        self.messages.append(message)


class SmtpFactory:
    """Records every connection; `fail` makes each one raise like a dropped server."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.connections: list[FakeSmtp] = []

    def __call__(self, host: str, port: int) -> FakeSmtp:
        if self.fail:
            self.connections.append(FakeSmtp(host, port))
            raise OSError("connection refused")
        connection = FakeSmtp(host, port)
        self.connections.append(connection)
        return connection


def _notifier(
    factory: SmtpFactory,
    recipients: tuple[str, ...] = ("r@example.com",),
    sleep: Callable[[float], None] = time.sleep,
) -> EmailNotifier:
    return EmailNotifier(
        "smtp.example.com",
        587,
        "gate@example.com",
        "gate",
        "pw",
        recipients,
        factory,  # type: ignore[arg-type]
        sleep,
    )


def _no_sleep(seconds: float) -> None:
    return None


def test_email_sent() -> None:
    factory = SmtpFactory()
    _notifier(factory, ("a@example.com", "b@example.com")).send_candidate_ready(
        REF, TABLE, LINK
    )
    (connection,) = factory.connections
    assert connection.events[:3] == [
        "connect smtp.example.com:587",
        "starttls",
        "login gate",
    ]
    (message,) = connection.messages
    assert message["Subject"] == "[Guardian] guardian-short v3 is ready for review"
    assert message["To"] == "a@example.com, b@example.com"
    assert message["From"] == "gate@example.com"
    assert LINK in message.get_content()
    assert "| rule |" in message.get_content()


def test_email_retries_once_then_raises() -> None:
    factory = SmtpFactory(fail=True)
    with pytest.raises(NotificationError) as raised:
        _notifier(factory, sleep=_no_sleep).send_candidate_ready(REF, TABLE, LINK)
    assert len(factory.connections) == 2
    assert isinstance(raised.value.__cause__, OSError)


class FailOnce(SmtpFactory):
    """The first connection drops; the retry gets through."""

    def __call__(self, host: str, port: int) -> FakeSmtp:
        self.fail = not self.connections
        return super().__call__(host, port)


def test_email_retry_succeeds_after_a_dropped_connection() -> None:
    delays: list[float] = []
    factory = FailOnce()
    _notifier(factory, sleep=delays.append).send_candidate_ready(REF, TABLE, LINK)
    assert len(factory.connections) == 2
    assert len(factory.connections[1].messages) == 1
    assert delays == [2.0]


def test_empty_reviewers_rejected() -> None:
    with pytest.raises(NotificationError):
        _notifier(SmtpFactory(), ())


def test_load_notifier_reads_secret_files(tmp_path: Path) -> None:
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "smtp_password.txt").write_text("s3cret\n", encoding="utf-8")
    (secrets / "gate_reviewers.txt").write_text(
        "a@example.com\n\n  b@example.com  \n", encoding="utf-8"
    )
    notifier = load_email_notifier(tmp_path, ComparisonGateSettings())
    assert notifier.recipients == ("a@example.com", "b@example.com")


def test_load_notifier_blank_reviewers_rejected(tmp_path: Path) -> None:
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "smtp_password.txt").write_text("s3cret", encoding="utf-8")
    (secrets / "gate_reviewers.txt").write_text("\n  \n", encoding="utf-8")
    with pytest.raises((NotificationError, ValueError)):
        load_email_notifier(tmp_path, ComparisonGateSettings())


def test_starttls_verifies_the_server_certificate() -> None:
    factory = SmtpFactory()
    _notifier(factory).send_candidate_ready(REF, TABLE, LINK)
    context = factory.connections[0].tls_context
    assert context is not None
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
