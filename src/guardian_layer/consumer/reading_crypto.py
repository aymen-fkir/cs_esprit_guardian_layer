"""Decrypt a Kafka message, parse device keys and check reading signatures."""

import base64
import binascii
import json
from collections.abc import Mapping
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from guardian_layer.utils.helpers import decrypt_data
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

ED25519_KEY_BYTES = 32


class ReadingCrypto:
    """The cryptography the validator needs, around Guardian's RSA private key."""

    def __init__(self, private_key: rsa.RSAPrivateKey) -> None:
        self._private_key = private_key

    def decrypt(self, message: bytes) -> dict[str, Any] | None:
        """The reading as a dict, or None if the message cannot be decrypted or
        parsed."""
        try:
            reading = json.loads(decrypt_data(message, self._private_key))
        except (ValueError, TypeError):
            # ValueError covers a failed decryption, bad UTF-8 and bad JSON;
            # the ciphertext is not logged, only its size
            logger.warning(
                "reading dropped: undecryptable message (%d bytes)", len(message)
            )
            return None
        if not isinstance(reading, dict):
            logger.warning("reading dropped: decrypted message is not a JSON object")
            return None
        return reading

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
    def verify_signature(key: Ed25519PublicKey, reading: Mapping[str, Any]) -> bool:
        """Whether reading["sig"] is the device's ed25519 signature of the reading.

        The signature is only checked: it travels as base64 text and is turned back
        into bytes for verify(), nothing more.
        """
        try:
            encoded_signature = reading.get("sig")
            if not isinstance(encoded_signature, str):
                return False
            signature = base64.b64decode(encoded_signature, validate=True)
            key.verify(signature, ReadingCrypto.signed_bytes(reading))
        except (InvalidSignature, ValueError, TypeError):
            return False
        return True
