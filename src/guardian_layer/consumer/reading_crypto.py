"""Decrypt a Kafka message, parse device keys and check reading signatures."""

import base64
import binascii
import json
from collections.abc import Mapping
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from guardian_layer.utils.helpers import decrypt_data
from guardian_layer.utils.log_throttle import LogThrottle
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

ED25519_KEY_BYTES = 32
ED25519_SIG_BYTES = 64


class ReadingCrypto:
    """The cryptography the validator needs, around Guardian's RSA private key."""

    def __init__(
        self, private_key: rsa.RSAPrivateKey, log_interval_seconds: float = 30.0
    ) -> None:
        self._private_key = private_key
        self._throttle = LogThrottle(log_interval_seconds)

    def decrypt(self, message: bytes) -> dict[str, Any] | None:
        """The reading as a dict, or None if the message cannot be decrypted or
        parsed."""
        try:
            reading = json.loads(decrypt_data(message, self._private_key))
        except (ValueError, TypeError):
            # ValueError covers a failed decryption, bad UTF-8 and bad JSON;
            # the ciphertext is not logged, only its size
            self._warn("undecryptable message", f"{len(message)} bytes")
            return None
        if not isinstance(reading, dict):
            self._warn("decrypted message is not a JSON object")
            return None
        return reading

    def _warn(self, reason: str, detail: str = "") -> None:
        # no device_id before decryption: every message shares one line per reason
        suppressed = self._throttle.allow(LogThrottle.NO_DEVICE, reason)
        if suppressed is None:
            return
        logger.warning(
            "reading dropped: %s%s (%d similar suppressed)",
            reason,
            f": {detail}" if detail else "",
            suppressed,
        )

    @staticmethod
    def load_public_key(encoded: str) -> Ed25519PublicKey:
        """A get_device_key answer: base64 of the raw 32 bytes or of a DER public
        key."""
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError, TypeError) as error:
            raise ValueError("key is not base64") from error
        if len(raw) == ED25519_KEY_BYTES:
            return Ed25519PublicKey.from_public_bytes(raw)
        try:
            key = serialization.load_der_public_key(raw)
        except ValueError as error:
            raise ValueError("key is not a valid public key") from error
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError("key is not ed25519")
        return key

    @staticmethod
    def signed_bytes(reading: Mapping[str, Any]) -> bytes:
        # assumed until checked against the twin: compact JSON, sorted keys, without sig
        unsigned = {key: value for key, value in reading.items() if key != "sig"}
        return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()

    @staticmethod
    def decode_signature(value: Any) -> bytes | None:
        """The raw 64-byte signature, or None if it is missing or malformed."""
        if not isinstance(value, str):
            return None
        try:
            signature = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError):
            return None
        return signature if len(signature) == ED25519_SIG_BYTES else None
