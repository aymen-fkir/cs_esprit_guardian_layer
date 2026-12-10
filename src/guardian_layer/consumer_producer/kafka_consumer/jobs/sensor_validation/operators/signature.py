"""PyFlink operator verifying per-device Ed25519 payload signatures."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

from pyflink.datastream.functions import ProcessFunction
from pyflink.datastream.output_tag import OutputTag

from guardian_layer.consumer_producer.kafka_consumer.mcp_client.client import (
    McpToolClient,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import (
    REJECTED,
    reject,
)

from ..auth.key_providers import (
    CompositeKeyProvider,
    DeviceKeyProvider,
    KeyProvider,
    VaultFileKeyProvider,
)
from ..auth.verifier import Ed25519SignatureVerifier


class VerifySignature(ProcessFunction):
    """Verify Ed25519 signatures on parsed JSON payloads using Vault or MCP keys."""

    def __init__(
        self,
        skip_verification: bool = False,
        mcp_url: str | None = None,
        vault_secrets_dir: str | None = None,
        key_source: str | None = None,
    ):
        super().__init__()
        self._skip = skip_verification
        self._mcp_url = mcp_url
        self._vault_secrets_dir = vault_secrets_dir
        self._key_source = key_source

    def open(self, runtime_context):
        # created here, not in __init__: the client holds threads and
        # sockets and can't be pickled
        self._client = None
        self._verifier = None
        if self._skip:
            return

        vault_dir = (
            self._vault_secrets_dir
            if self._vault_secrets_dir is not None
            else os.getenv("VAULT_SECRETS_DIR", "")
        ).strip()
        key_source = (
            (
                self._key_source
                if self._key_source is not None
                else os.getenv("KEY_SOURCE", "")
            )
            .strip()
            .lower()
        )
        if not key_source:
            key_source = "vault_then_mcp" if vault_dir else "mcp"
        if key_source not in ("vault", "mcp", "vault_then_mcp"):
            raise ValueError(f"Unsupported KEY_SOURCE: {key_source!r}")

        provider: KeyProvider
        if key_source in ("vault", "vault_then_mcp"):
            if not vault_dir:
                raise ValueError("VAULT_SECRETS_DIR must be set for Vault key lookup")
            grace_s = float(os.getenv("VAULT_ROTATION_GRACE_SECONDS", "3600"))
            allow_channel = os.getenv(
                "VAULT_ALLOW_CHANNEL_KEY", "false"
            ).strip().lower() in ("1", "true", "yes")
            channel_relpath = os.getenv(
                "VAULT_CHANNEL_KEY_PATH", "comm/twin/guardian/public"
            )
            vault_provider = VaultFileKeyProvider(
                secrets_dir=vault_dir,
                channel_key_relpath=channel_relpath,
                allow_channel_key=allow_channel,
                rotation_grace_s=grace_s,
            )
            if allow_channel:
                channel_file = vault_provider._find_channel_file()
                if channel_file is not None and not vault_provider._read_key_file(
                    channel_file, refresh=True
                ):
                    raise ValueError(
                        f"VAULT_ALLOW_CHANNEL_KEY=true points to {channel_file}, "
                        "which does not contain a valid Ed25519 public key "
                        "(comm/* channel keys are X25519 encryption keys)"
                    )
            if key_source == "vault":
                provider = vault_provider
            else:
                mcp_url = self._mcp_url or os.getenv(
                    "MCP_URL", "http://twin_layer:8000/sse"
                )
                self._client = McpToolClient(url=mcp_url, timeout_s=15.0)
                provider = CompositeKeyProvider(
                    primary=vault_provider,
                    fallback=DeviceKeyProvider(self._client),
                )
        else:
            mcp_url = self._mcp_url or os.getenv(
                "MCP_URL", "http://twin_layer:8000/sse"
            )
            self._client = McpToolClient(url=mcp_url, timeout_s=15.0)
            provider = DeviceKeyProvider(self._client)

        self._verifier = Ed25519SignatureVerifier(provider)

    def close(self):
        if self._client is not None:
            self._client.close()

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        if self._skip or self._verifier is None:
            yield value
            return

        payload = json.loads(value)  # already validated by ParseJson

        # NOTE: McpError from the key lookup is deliberately NOT caught.
        # An MCP outage fails the task and Flink restarts from the last
        # checkpoint instead of sending valid messages to the DLQ.
        if not self._verifier.has_key(payload):
            yield (
                REJECTED,
                reject("E201_UNKNOWN_DEVICE", "no public key for device", payload),
            )
            return

        if not self._verifier.verify(payload):
            yield (
                REJECTED,
                reject("E200_BAD_SIGNATURE", "signature mismatch", payload),
            )
            return

        payload.pop("sig", None)
        yield json.dumps(payload)
