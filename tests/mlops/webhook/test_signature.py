"""verify_signature against MLflow's own signer (mlflow/webhooks/delivery.py)."""

import time

from guardian_layer.mlops.webhook.utils.helpers import verify_signature
from webhook.fakes import SECRET, event, signed


def check(headers: dict[str, str], body: bytes, now: float | None = None) -> bool:
    return verify_signature(
        SECRET,
        headers["X-MLflow-Delivery-Id"],
        headers["X-MLflow-Timestamp"],
        body,
        headers["X-MLflow-Signature"],
        now=time.time() if now is None else now,
        replay_window_s=300,
    )


def test_signature_roundtrip_matches_mlflow() -> None:
    body = event()
    assert check(signed(body), body)


def test_wrong_secret_fails() -> None:
    body = event()
    assert not check(signed(body, secret="other"), body)


def test_changed_body_fails() -> None:
    assert not check(signed(event()), event(version="4"))


def test_stale_and_future_timestamps_fail() -> None:
    body = event()
    headers = signed(body)
    sent = int(headers["X-MLflow-Timestamp"])
    assert check(headers, body, now=sent + 300)
    assert not check(headers, body, now=sent + 301)
    assert not check(headers, body, now=sent - 301)


def test_non_integer_timestamp_fails() -> None:
    body = event()
    assert not check(signed(body, timestamp="soon"), body)


def test_non_ascii_signature_fails() -> None:
    body = event()
    headers = signed(body) | {"X-MLflow-Signature": "v1,é"}
    assert not check(headers, body)
