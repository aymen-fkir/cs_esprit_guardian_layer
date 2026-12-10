"""PyFlink JWE decryption and encryption operators backed by Vault Agent keys."""

from __future__ import annotations

import os
from collections.abc import Iterator

from pyflink.datastream.functions import ProcessFunction
from pyflink.datastream.output_tag import OutputTag

from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import (
    REJECTED,
    reject,
)

from ..crypto.exceptions import JweDecryptionError, JweFormatError
from ..crypto.jwe_keyring import VaultJweKeyRing
from ..helpers.env import build_jwe_keyring, jwe_is_active


class DecryptJwe(ProcessFunction):
    """Verify and decrypt inbound JWE telemetry in ``prod`` using Vault private keys.

    Inactive outside ``ENVIRONMENT=prod`` or when ``JWE_DECRYPT`` is false.
    """

    def __init__(
        self,
        vault_secrets_dir: str | None = None,
        peer: str | None = None,
        environment: str | None = None,
        decrypt_enabled: bool | None = None,
    ):
        super().__init__()
        self._vault_secrets_dir = vault_secrets_dir
        self._peer = peer
        self._environment = environment
        self._decrypt_enabled = decrypt_enabled

    def open(self, runtime_context):
        self._keyring: VaultJweKeyRing | None = None
        self._active_peer = (
            (self._peer if self._peer is not None else os.getenv("JWE_PEER", "twin"))
            .strip()
            .lower()
        )
        if not jwe_is_active(
            self._environment,
            self._decrypt_enabled,
            "JWE_DECRYPT",
            default_enabled=True,
        ):
            return
        self._keyring = build_jwe_keyring(self._vault_secrets_dir)

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        if self._keyring is None:
            yield value
            return

        # NOTE: JweKeyUnavailableError propagates intentionally so Vault Agent
        # startup/mount issues restart the task from checkpoint instead of
        # routing encrypted telemetry to the DLQ.
        try:
            yield self._keyring.decrypt_from_peer(value, peer=self._active_peer)
        except JweFormatError as e:
            yield REJECTED, reject("E150_NOT_JWE", str(e), value)
        except JweDecryptionError as e:
            yield REJECTED, reject("E151_JWE_DECRYPT_FAILED", str(e), value)


class EncryptJwe(ProcessFunction):
    """Encrypt outbound payloads as JWE in ``prod`` using peer Vault public keys."""

    def __init__(
        self,
        vault_secrets_dir: str | None = None,
        peer: str | None = None,
        environment: str | None = None,
        encrypt_enabled: bool | None = None,
        alg: str | None = None,
        enc: str | None = None,
    ):
        super().__init__()
        self._vault_secrets_dir = vault_secrets_dir
        self._peer = peer
        self._environment = environment
        self._encrypt_enabled = encrypt_enabled
        self._alg = alg
        self._enc = enc

    def open(self, runtime_context):
        self._keyring: VaultJweKeyRing | None = None
        self._active_peer = (
            (
                self._peer
                if self._peer is not None
                else os.getenv("JWE_OUTPUT_PEER", "guardian")
            )
            .strip()
            .lower()
        )
        self._active_enc = (
            self._enc if self._enc is not None else os.getenv("JWE_ENC", "A256GCM")
        ).strip()
        if not jwe_is_active(
            self._environment,
            self._encrypt_enabled,
            "JWE_ENCRYPT_OUTPUT",
            default_enabled=False,
        ):
            return
        self._keyring = build_jwe_keyring(self._vault_secrets_dir)

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[str]:
        if self._keyring is None:
            yield value
            return

        yield self._keyring.encrypt_for_peer(
            value,
            peer=self._active_peer,
            alg=self._alg,
            enc=self._active_enc,
        )
