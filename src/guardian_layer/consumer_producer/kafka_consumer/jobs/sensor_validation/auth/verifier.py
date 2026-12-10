"""Ed25519 payload signature verifier over canonical JSON."""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .key_providers import KeyProvider, MultiKeyProvider


class Ed25519SignatureVerifier:
    """Verify Ed25519 signatures computed over sorted compact JSON payloads."""

    def __init__(
        self,
        keys: KeyProvider,
        id_field: str = "device_id",
        sig_field: str = "sig",
    ):
        self._keys = keys
        self.id_field = id_field
        self.sig_field = sig_field

    def _canonical(self, payload: dict[str, Any]) -> bytes:
        body = {k: v for k, v in payload.items() if k != self.sig_field}
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()

    def _get_candidates(
        self, device_id: str, refresh: bool = False
    ) -> list[Ed25519PublicKey]:
        if isinstance(self._keys, MultiKeyProvider):
            return list(self._keys.get_all(device_id, refresh=refresh))
        key = self._keys.get(device_id, refresh=refresh)
        return [key] if key is not None else []

    def has_key(self, payload: dict[str, Any]) -> bool:
        device_id = payload.get(self.id_field)
        return isinstance(device_id, str) and bool(self._get_candidates(device_id))

    def verify(self, payload: dict[str, Any]) -> bool:
        device_id = payload.get(self.id_field)
        sig_b64 = payload.get(self.sig_field)
        if not isinstance(device_id, str) or not isinstance(sig_b64, str):
            return False
        try:
            sig = base64.b64decode(sig_b64, validate=True)
        except (binascii.Error, ValueError):
            return False

        message = self._canonical(payload)
        for refresh in (False, True):  # second pass handles a rotated key
            keys = self._get_candidates(device_id, refresh=refresh)
            if not keys:
                return False
            for key in keys:
                try:
                    key.verify(sig, message)
                    return True
                except InvalidSignature:
                    continue
        return False
