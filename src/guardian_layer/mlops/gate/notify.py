"""Email reviewers when a candidate passes the gate (#142)."""

from __future__ import annotations

import os
import smtplib
import ssl
import time
from collections.abc import Callable
from email.message import EmailMessage
from pathlib import Path

from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_fixed,
)

from guardian_layer.mlops.credentials import read_secret_file
from guardian_layer.mlops.gate.exceptions import NotificationError
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.utils.config import ComparisonGateSettings

PASSWORD_FILE = "smtp_password.txt"
REVIEWERS_FILE = "gate_reviewers.txt"
# a dropped or timed-out connection may get through on a second try; a refused
# login, sender or recipient (any other SMTPException) never will
TRANSIENT_ERRORS = (
    smtplib.SMTPServerDisconnected,
    smtplib.SMTPConnectError,
    ConnectionError,
    TimeoutError,
)


class EmailNotifier:
    def __init__(
        self,
        host: str,
        port: int,
        sender: str,
        username: str,
        password: str,
        recipients: tuple[str, ...],
        timeout: float,
        attempts: int,
        retry_delay: float,
        smtp_factory: Callable[..., smtplib.SMTP] = smtplib.SMTP,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not recipients:
            raise NotificationError("no reviewers to email")
        self._host = host
        self._port = port
        self._sender = sender
        self._username = username
        self._password = password
        self.recipients = recipients
        self._timeout = timeout
        self._attempts = attempts
        self._retry_delay = retry_delay
        self._smtp_factory = smtp_factory
        self._sleep = sleep

    def _message(self, ref: CandidateRef, table: str, link: str) -> EmailMessage:
        message = EmailMessage()
        message["Subject"] = (
            f"[Guardian] {ref.model_name} v{ref.version} is ready for review"
        )
        message["From"] = self._sender
        message["To"] = ", ".join(self.recipients)
        message.set_content(f"Review it in MLflow: {link}\n\n{table}")
        return message

    def _send(self, message: EmailMessage) -> None:
        # bounds connect and every reply: a silent server can't hang the task
        with self._smtp_factory(self._host, self._port, timeout=self._timeout) as smtp:
            # verify the server certificate before the password is sent
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(self._username, self._password)
            try:
                smtp.send_message(message)
            # the server may have accepted it before the line dropped: a retry could
            # email twice. Fail instead; the gate's rerun resends (no notified_at yet)
            except TRANSIENT_ERRORS as error:
                raise NotificationError(
                    f"connection to {self._host}:{self._port} dropped while "
                    f"sending: {error}"
                ) from error

    def send_plain(self, subject: str, body: str) -> None:
        """Email `subject`/`body` to the configured reviewers (#146 alerts)."""
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = self._sender
        message["To"] = ", ".join(self.recipients)
        message.set_content(body)
        self._deliver(message)

    def send_candidate_ready(self, ref: CandidateRef, table: str, link: str) -> None:
        """Email `table` (the logged comparison.md) and the review link."""
        self._deliver(self._message(ref, table, link))

    def _deliver(self, message: EmailMessage) -> None:
        attempts = Retrying(
            stop=stop_after_attempt(self._attempts),
            wait=wait_fixed(self._retry_delay),
            retry=retry_if_exception_type(TRANSIENT_ERRORS),
            sleep=self._sleep,
            reraise=True,
        )
        try:
            attempts(self._send, message)
        # SMTPException and ssl.SSLError are OSErrors: one error type for callers
        except OSError as error:
            raise NotificationError(
                f"could not email reviewers via {self._host}:{self._port}: {error}"
            ) from error


def load_email_notifier(root: Path, settings: ComparisonGateSettings) -> EmailNotifier:
    reviewers = read_secret_file(root, REVIEWERS_FILE)
    recipients = tuple(line.strip() for line in reviewers.splitlines() if line.strip())
    host = os.environ.get("GUARDIAN_SMTP_HOST", "").strip() or settings.smtp_host
    port_raw = os.environ.get("GUARDIAN_SMTP_PORT", "").strip()
    port = int(port_raw) if port_raw else settings.smtp_port
    sender = os.environ.get("GUARDIAN_SMTP_SENDER", "").strip() or settings.smtp_sender
    username = (
        os.environ.get("GUARDIAN_SMTP_USERNAME", "").strip() or settings.smtp_username
    )
    return EmailNotifier(
        host,
        port,
        sender,
        username,
        read_secret_file(root, PASSWORD_FILE),
        recipients,
        settings.smtp_timeout_seconds,
        settings.smtp_send_attempts,
        settings.smtp_retry_delay_seconds,
    )
