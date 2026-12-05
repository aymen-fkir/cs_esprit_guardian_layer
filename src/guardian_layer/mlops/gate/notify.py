"""Email reviewers when a candidate passes the gate (#142)."""

from __future__ import annotations

import smtplib
import ssl
import time
from collections.abc import Callable
from email.message import EmailMessage
from pathlib import Path

from tenacity import (
    RetryError,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_fixed,
)

from guardian_layer.mlops.credentials import read_secret_file
from guardian_layer.mlops.gate.exceptions import NotificationError
from guardian_layer.mlops.gate.schema import CandidateRef
from guardian_layer.utils.config import ComparisonGateSettings

PASSWORD_FILE = "smtp_password.txt"
REVIEWERS_FILE = "gate_reviewers.txt"
RETRY_DELAY_SECONDS = 2.0
SEND_ATTEMPTS = 2  # the first try plus one retry


def review_link(ui_url: str, ref: CandidateRef) -> str:
    """MLflow UI page of the version; `ui_url` is the browser address, not the
    Docker-internal tracking URI."""
    return f"{ui_url.rstrip('/')}/#/models/{ref.model_name}/versions/{ref.version}"


class EmailNotifier:
    def __init__(
        self,
        host: str,
        port: int,
        sender: str,
        username: str,
        password: str,
        recipients: tuple[str, ...],
        smtp_factory: Callable[[str, int], smtplib.SMTP] = smtplib.SMTP,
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
        with self._smtp_factory(self._host, self._port) as smtp:
            # verify the server certificate before the password is sent
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(self._username, self._password)
            smtp.send_message(message)

    def send_candidate_ready(self, ref: CandidateRef, table: str, link: str) -> None:
        """Email `table` (the logged comparison.md) and the review link."""
        # smtplib errors are OSErrors; retry a dropped connection once
        attempts = Retrying(
            stop=stop_after_attempt(SEND_ATTEMPTS),
            wait=wait_fixed(RETRY_DELAY_SECONDS),
            retry=retry_if_exception_type(OSError),
            sleep=self._sleep,
        )
        try:
            attempts(self._send, self._message(ref, table, link))
        except RetryError as error:
            raise NotificationError(
                f"could not email reviewers via {self._host}:{self._port}"
            ) from error.last_attempt.exception()


def load_email_notifier(root: Path, settings: ComparisonGateSettings) -> EmailNotifier:
    reviewers = read_secret_file(root, REVIEWERS_FILE)
    recipients = tuple(line.strip() for line in reviewers.splitlines() if line.strip())
    return EmailNotifier(
        settings.smtp_host,
        settings.smtp_port,
        settings.smtp_sender,
        settings.smtp_username,
        read_secret_file(root, PASSWORD_FILE),
        recipients,
    )
