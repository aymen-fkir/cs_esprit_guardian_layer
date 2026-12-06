import json
import os
from collections.abc import Iterator

from pydantic import ValidationError
from pyflink.common import Types
from pyflink.datastream.functions import KeyedBroadcastProcessFunction, ProcessFunction
from pyflink.datastream.output_tag import OutputTag
from pyflink.datastream.state import MapStateDescriptor

from guardian_layer.consumer_producer.kafka_consumer.mcp_client.client import (
    McpToolClient,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import (
    REJECTED,
    reject,
)
from guardian_layer.data_transformer.factory_transformer import TransformerFactory
from guardian_layer.data_transformer.transformer.twin_v1 import (
    TransformDropped,
    TransformRejected,
)

from .jwe import (
    JweDecryptionError,
    JweFormatError,
    VaultJweKeyRing,
)
from .signature import (
    CompositeKeyProvider,
    DeviceKeyProvider,
    Ed25519SignatureVerifier,
    KeyProvider,
    VaultFileKeyProvider,
)

# ----------------------------------------------------------------------
# Convention: every operator receives and emits a JSON *string*
# (Types.STRING()). Each function json.loads() on entry and
# json.dumps() / model_dump_json() on exit. Never pass dicts or
# Sensor objects between operators.
# ----------------------------------------------------------------------

DEVICE_METADATA = MapStateDescriptor(
    "device_metadata",
    Types.STRING(),  # device_id
    Types.STRING(),  # JSON metadata
)


class ParseJson(ProcessFunction):
    """
    First operator, always runs (dev and prod).
    Guarantees that everything downstream is a JSON object with a
    string device_id, so key_by can never crash on a bad record.
    """

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as e:
            yield REJECTED, reject("E100_DESERIALIZE", str(e), value)
            return

        if not isinstance(payload, dict):
            yield (
                REJECTED,
                reject("E100_DESERIALIZE", "payload is not an object", value),
            )
            return

        device_id = payload.get("device_id")
        if not isinstance(device_id, str) or not device_id:
            yield (
                REJECTED,
                reject(
                    "E101_MISSING_DEVICE_ID",
                    "device_id missing or not a string",
                    payload,
                ),
            )
            return

        yield value


class VerifySignature(ProcessFunction):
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


def _is_truthy(value: str | None, *, default: bool = False) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes")


def _jwe_is_active(
    environment: str | None,
    enabled: bool | None,
    env_var: str,
    *,
    default_enabled: bool,
) -> bool:
    """Return True only when running in ``prod`` and the JWE toggle is enabled."""
    resolved_env = (
        (environment if environment is not None else os.getenv("ENVIRONMENT", "prod"))
        .strip()
        .lower()
    )
    if resolved_env != "prod":
        return False
    if enabled is not None:
        return enabled
    return _is_truthy(os.getenv(env_var), default=default_enabled)


def _build_jwe_keyring(vault_secrets_dir: str | None) -> VaultJweKeyRing:
    """Instantiate a Vault JWE key ring from an explicit path or environment."""
    vault_dir = (
        vault_secrets_dir
        if vault_secrets_dir is not None
        else os.getenv("VAULT_SECRETS_DIR", "")
    ).strip()
    if not vault_dir:
        raise ValueError("VAULT_SECRETS_DIR must be set for Vault JWE operations")
    grace_s = float(os.getenv("VAULT_ROTATION_GRACE_SECONDS", "3600"))
    return VaultJweKeyRing(vault_dir, rotation_grace_s=grace_s)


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
        if not _jwe_is_active(
            self._environment,
            self._decrypt_enabled,
            "JWE_DECRYPT",
            default_enabled=True,
        ):
            return
        self._keyring = _build_jwe_keyring(self._vault_secrets_dir)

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
        if not _jwe_is_active(
            self._environment,
            self._encrypt_enabled,
            "JWE_ENCRYPT_OUTPUT",
            default_enabled=False,
        ):
            return
        self._keyring = _build_jwe_keyring(self._vault_secrets_dir)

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


class DeviceEnrichment(KeyedBroadcastProcessFunction):
    def process_broadcast_element(self, value, ctx) -> None:
        """Receive metadata updates and update the broadcast state."""
        try:
            metadata = json.loads(value)
            device_id = metadata["device_id"]
        except (json.JSONDecodeError, KeyError, TypeError):
            # A bad record on the metadata topic must not kill the job.
            return

        state = ctx.get_broadcast_state(DEVICE_METADATA)

        if metadata.get("operation") == "delete":
            state.remove(device_id)
            return

        state.put(device_id, value)

    def process_element(self, value, ctx) -> Iterator[str]:  # type: ignore[override]
        """Attach broadcast metadata (if any) under 'device_metadata'."""
        event = json.loads(value)  # validated by ParseJson
        device_id = event["device_id"]

        state = ctx.get_broadcast_state(DEVICE_METADATA)
        metadata = state.get(device_id)

        if metadata is None:
            # Metadata not available yet: pass the event through unenriched.
            yield value
            return

        yield json.dumps({**event, "device_metadata": json.loads(metadata)})


class EnrichAndTransform(ProcessFunction):
    """Build and validate the Sensor model. Emits sensor JSON."""

    def __init__(self, transformer_name: str = "twin_v1"):
        super().__init__()
        self._name = transformer_name

    def open(self, runtime_context):
        self._transformer = TransformerFactory.create(self._name)

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as e:
            yield REJECTED, reject("E100_DESERIALIZE", str(e), value)
            return

        try:
            sensor = self._transformer.transform(payload)
        except TransformDropped:
            return
        except TransformRejected as e:
            yield REJECTED, reject(e.code, e.detail, payload)
            return
        except ValidationError as e:
            yield REJECTED, reject("E300_SCHEMA", e.json(), payload)
            return
        except ValueError as e:
            yield REJECTED, reject("E400_SENSOR_VALIDATION", str(e), payload)
            return
        except Exception as e:
            yield REJECTED, reject("E500_ENRICHMENT", repr(e), payload)
            return

        yield sensor.model_dump_json()


class TransformTwin(ProcessFunction):
    def __init__(self, transformer_name: str = "twin_v1"):
        super().__init__()
        self._name = transformer_name

    def open(self, runtime_context):
        self._transformer = TransformerFactory.create(self._name)

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as e:
            yield REJECTED, reject("E100_DESERIALIZE", str(e), value)
            return

        try:
            sensor = self._transformer.transform(payload)
        except TransformDropped:
            return  # expected; skip, optionally count a metric
        except TransformRejected as e:
            yield REJECTED, reject(e.code, e.detail, payload)
            return
        except Exception as e:
            yield REJECTED, reject("E400_SENSOR_VALIDATION", repr(e), payload)
            return

        yield sensor.model_dump_json()
