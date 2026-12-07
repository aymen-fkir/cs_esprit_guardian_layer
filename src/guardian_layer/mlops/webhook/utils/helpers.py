"""MLflow's webhook signature (mlflow/webhooks/delivery.py, MLflow 3.18)."""

import base64
import hashlib
import hmac

SIGNATURE_VERSION = "v1"


def verify_signature(
    secret: str,
    delivery_id: str,
    timestamp: str,
    body: bytes,
    signature: str,
    now: float,
    replay_window_s: int,
) -> bool:
    """HMAC-SHA256 of "<delivery id>.<timestamp>.<body>", sent as "v1,<base64>"."""
    try:
        sent = int(timestamp)
    except ValueError:
        return False
    if abs(now - sent) > replay_window_s:  # a replayed old delivery
        return False
    digest = hmac.new(
        secret.encode(), f"{delivery_id}.{timestamp}.".encode() + body, hashlib.sha256
    ).digest()
    expected = f"{SIGNATURE_VERSION},{base64.b64encode(digest).decode()}"
    return hmac.compare_digest(expected.encode(), signature.encode())
