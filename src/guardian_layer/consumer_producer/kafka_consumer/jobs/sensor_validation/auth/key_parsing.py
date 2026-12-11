"""Ed25519 public-key parsing and Vault secret extraction helpers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import (
    load_der_public_key,
    load_pem_public_key,
)

from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


def parse_ed25519_public_key(raw_key: str) -> Ed25519PublicKey:
    """Parse an Ed25519 public key from PEM or Base64 (raw 32-byte / SPKI DER)."""
    text = raw_key.strip()
    if not text:
        raise ValueError("empty public key")

    if text.startswith("-----BEGIN "):
        key = load_pem_public_key(text.encode("utf-8"))
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError("not an Ed25519 key")
        return key

    raw = base64.b64decode(text, validate=True)
    if len(raw) == 32:
        return Ed25519PublicKey.from_public_bytes(raw)
    key = load_der_public_key(raw)  # SPKI DER fallback
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("not an Ed25519 key")
    return key


def is_safe_device_id(device_id: str) -> bool:
    """Ensure a device ID cannot traverse outside the Vault devices directory."""
    return (
        bool(device_id)
        and "/" not in device_id
        and "\\" not in device_id
        and ".." not in device_id
        and "\x00" not in device_id
    )


def extract_keys_from_text(
    text: str, *, is_json: bool
) -> list[tuple[bytes, Ed25519PublicKey]]:
    """Extract and deduplicate Ed25519 public keys from PEM or Vault JSON text."""
    stripped = text.strip()
    if not stripped:
        return []

    raw_candidates: list[str] = []
    if is_json or stripped.startswith("{"):
        payload = json.loads(stripped)
        if not isinstance(payload, dict):
            return []
        inner = payload["data"] if isinstance(payload.get("data"), dict) else payload
        fingerprint = inner.get("fingerprint")
        for field_name in ("public_key", "key"):
            val = inner.get(field_name)
            if isinstance(val, str) and val.strip():
                if isinstance(fingerprint, str) and fingerprint:
                    digest = hashlib.sha256(val.encode()).hexdigest()
                    if digest != fingerprint:
                        raise ValueError("public key failed integrity check")
                raw_candidates.append(val)
        prev = inner.get("previous_public_key")
        if isinstance(prev, str) and prev.strip():
            raw_candidates.append(prev)
        extra = inner.get("keys")
        if isinstance(extra, list):
            raw_candidates.extend(k for k in extra if isinstance(k, str) and k.strip())
    else:
        raw_candidates.append(stripped)

    parsed: list[tuple[bytes, Ed25519PublicKey]] = []
    seen: set[bytes] = set()
    for candidate in raw_candidates:
        try:
            key = parse_ed25519_public_key(candidate)
        except (binascii.Error, ValueError) as exc:
            logger.warning("Skipping unusable key in Vault secret: %s", exc)
            continue
        raw_bytes = key.public_bytes_raw()
        if raw_bytes not in seen:
            seen.add(raw_bytes)
            parsed.append((raw_bytes, key))
    return parsed
