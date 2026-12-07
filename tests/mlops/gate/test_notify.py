from __future__ import annotations

import smtplib
import ssl
import time
from collections.abc import Callable
from email.message import EmailMessage
from pathlib import Path

import pytest

from guardian_layer.mlops.gate.exceptions import NotificationError
from guardian_layer.mlops.gate.notify import EmailNotifier, load_email_notifier
from guardian_layer.mlops.gate.pipeline.report import render_table
from guardian_layer.mlops.gate.pipeline.rules import evaluate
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
    def __init__(
        self, host: str, port: int, step_errors: dict[str, Exception] | None = None
    ) -> None:
        self.events: list[str] = [f"connect {host}:{port}"]
        self.messages: list[EmailMessage] = []
        self.tls_context: ssl.SSLContext | None = None
        self.step_errors = step_errors or {}  # step name -> error that step raises

    def _step(self, name: str) -> None:
        self.events.append(name)
        if name in self.step_errors:
            raise self.step_errors[name]

    def __enter__(self) -> FakeSmtp:
        return self

    def __exit__(self, *args: object) -> None:
        self.events.append("quit")

    def starttls(self, *, context: ssl.SSLContext | None = None) -> None:
        self.tls_context = context
        self._step("starttls")

    def login(self, user: str, password: str) -> None:
        self.events.append(f"login {user}")
        self._step("login")

    def send_message(self, message: EmailMessage) -> None:
        self._step("send")
        self.messages.append(message)


class SmtpFactory:
    """Records every connection; `fail` makes each one refused like a dropped server,
    `step_errors` makes that step of every session raise."""

    def __init__(
        self, fail: bool = False, step_errors: dict[str, Exception] | None = None
    ) -> None:
        self.fail = fail
        self.step_errors = step_errors
        self.connections: list[FakeSmtp] = []
        self.timeouts: list[float] = []

    def __call__(self, host: str, port: int, *, timeout: float) -> FakeSmtp:
        self.timeouts.append(timeout)
        connection = FakeSmtp(host, port, self.step_errors)
        self.connections.append(connection)
        if self.fail:
            raise ConnectionRefusedError("connection refused")
        return connection


def _notifier(
    factory: SmtpFactory,
    recipients: tuple[str, ...] = ("r@example.com",),
    sleep: Callable[[float], None] = time.sleep,
    attempts: int = 2,
    retry_delay: float = 2.0,
) -> EmailNotifier:
    return EmailNotifier(
        "smtp.example.com",
        587,
        "gate@example.com",
        "gate",
        "pw",
        recipients,
        30.0,
        attempts,
        retry_delay,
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

    def __call__(self, host: str, port: int, *, timeout: float) -> FakeSmtp:
        self.fail = not self.connections
        return super().__call__(host, port, timeout=timeout)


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


def test_load_notifier_respects_smtp_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "smtp_password.txt").write_text("s3cret\n", encoding="utf-8")
    (secrets / "gate_reviewers.txt").write_text("a@example.com\n", encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_SMTP_HOST", "smtp.override.internal")
    monkeypatch.setenv("GUARDIAN_SMTP_PORT", "2525")
    monkeypatch.setenv("GUARDIAN_SMTP_SENDER", "ops@override.internal")
    monkeypatch.setenv("GUARDIAN_SMTP_USERNAME", "ops-user")
    notifier = load_email_notifier(tmp_path, ComparisonGateSettings())
    assert notifier._host == "smtp.override.internal"
    assert notifier._port == 2525
    assert notifier._sender == "ops@override.internal"
    assert notifier._username == "ops-user"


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


def test_connects_with_the_timeout() -> None:
    factory = SmtpFactory()
    _notifier(factory).send_candidate_ready(REF, TABLE, LINK)
    assert factory.timeouts == [30.0]


@pytest.mark.parametrize(
    "error",
    [
        smtplib.SMTPAuthenticationError(535, b"bad credentials"),
        smtplib.SMTPRecipientsRefused({"r@example.com": (550, b"no such user")}),
        ssl.SSLError("certificate verify failed"),
    ],
)
def test_permanent_error_is_not_retried(error: Exception) -> None:
    step = "starttls" if isinstance(error, ssl.SSLError) else "login"
    factory = SmtpFactory(step_errors={step: error})
    with pytest.raises(NotificationError) as raised:
        _notifier(factory, sleep=_no_sleep).send_candidate_ready(REF, TABLE, LINK)
    assert len(factory.connections) == 1
    assert raised.value.__cause__ is error


def test_disconnect_is_retried_once() -> None:
    error = smtplib.SMTPServerDisconnected("server closed the connection")
    factory = SmtpFactory(step_errors={"login": error})
    with pytest.raises(NotificationError):
        _notifier(factory, sleep=_no_sleep).send_candidate_ready(REF, TABLE, LINK)
    assert len(factory.connections) == 2


def test_attempts_and_delay_come_from_the_caller() -> None:
    factory = SmtpFactory(fail=True)
    delays: list[float] = []
    notifier = _notifier(factory, sleep=delays.append, attempts=3, retry_delay=5.0)
    with pytest.raises(NotificationError):
        notifier.send_candidate_ready(REF, TABLE, LINK)
    assert len(factory.connections) == 3
    assert delays == [5.0, 5.0]


def test_disconnect_while_sending_is_not_retried() -> None:
    # the server may already have accepted the message: a retry could send it twice;
    # the gate's rerun resends it, since notified_at is only written after a send
    error = smtplib.SMTPServerDisconnected("server closed the connection")
    factory = SmtpFactory(step_errors={"send": error})
    with pytest.raises(NotificationError):
        _notifier(factory, sleep=_no_sleep).send_candidate_ready(REF, TABLE, LINK)
    assert len(factory.connections) == 1


# --- #145: deploy and reconcile alerts ------------------------------------------

ALERT_SUBJECT = "[guardian-layer] deploy failed: short_window v3 (production)"


def test_send_plain_sends_subject_and_text_to_reviewers() -> None:
    factory = SmtpFactory()
    notifier = _notifier(factory, ("a@example.com", "b@example.com"))
    notifier.send_plain(ALERT_SUBJECT, "step: load\nrollback: ok")
    (connection,) = factory.connections
    assert connection.events[:3] == [
        "connect smtp.example.com:587",
        "starttls",
        "login gate",
    ]
    (message,) = connection.messages
    assert message["Subject"] == ALERT_SUBJECT
    assert message["To"] == "a@example.com, b@example.com"
    assert message["From"] == "gate@example.com"
    assert message.get_content() == "step: load\nrollback: ok\n"


def test_send_plain_retries_a_dropped_connection() -> None:
    factory = FailOnce()
    _notifier(factory, sleep=_no_sleep).send_plain(ALERT_SUBJECT, "text")
    assert len(factory.connections) == 2
    assert len(factory.connections[1].messages) == 1


def test_send_plain_disconnect_while_sending_is_not_retried() -> None:
    error = smtplib.SMTPServerDisconnected("server closed the connection")
    factory = SmtpFactory(step_errors={"send": error})
    with pytest.raises(NotificationError):
        _notifier(factory, sleep=_no_sleep).send_plain(ALERT_SUBJECT, "text")
    assert len(factory.connections) == 1
