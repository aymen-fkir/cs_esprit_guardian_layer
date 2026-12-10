"""Per-reading Ed25519-signed trust confirmation verdicts and Twin JWE encryption."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pyflink.common import Row
from pyflink.datastream.functions import ProcessFunction
from pyflink.datastream.output_tag import OutputTag

from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation.crypto import (  # noqa: E501
    VaultJweKeyRing,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation.helpers.env import (  # noqa: E501
    build_jwe_keyring,
    jwe_is_active,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    KEYED_RECORD_TYPE,
)
from guardian_layer.utils.helpers import find_project_root

CONFIRMATION_TOPIC = os.getenv("KAFKA_CONFIRMATION_TOPIC", "telemetry-confirmation")
CONFIRMATION = OutputTag("confirmation", KEYED_RECORD_TYPE)

DEFAULT_TRUSTED_SCORE = 0.97
DEFAULT_UNTRUSTED_SCORE = 0.02
DEFAULT_VERDICT_TTL_SECONDS = 60
_ISO_Z_FMT = "%Y-%m-%dT%H:%M:%SZ"
_CANONICAL_FIELDS = (
    "device_id",
    "expires_at",
    "issued_at",
    "reading_id",
    "reasons",
    "state",
    "trust",
    "verdict_id",
)


class VerdictSigningKeyError(RuntimeError):
    """Raised when the Ed25519 verdict signing key cannot be located or parsed."""


def load_ed25519_private_key(raw: str) -> Ed25519PrivateKey:
    """Parse an Ed25519 private key from PEM, Vault JSON, or raw 32-byte base64."""
    text = raw.strip()
    if not text:
        raise VerdictSigningKeyError("Verdict signing key content is empty")

    if text.startswith("{"):
        try:
            doc = json.loads(text)
        except json.JSONDecodeError as exc:
            raise VerdictSigningKeyError(
                f"Invalid JSON in verdict signing key file: {exc}"
            ) from exc
        if isinstance(doc, dict):
            inner = doc.get("data")
            if isinstance(inner, dict):
                # Handle both Vault Agent `.Data` (nested `data`) and flat `.Data.data`
                nested = inner.get("data")
                source = nested if isinstance(nested, dict) else inner
            else:
                source = doc
            for field in ("private_key", "key", "ed25519_private_key"):
                candidate = source.get(field)
                if isinstance(candidate, str) and candidate.strip():
                    text = candidate.strip()
                    break

    if "-----BEGIN" in text:
        try:
            loaded = serialization.load_pem_private_key(
                text.encode("utf-8"), password=None
            )
        except Exception as exc:
            raise VerdictSigningKeyError(
                f"Failed to parse PEM verdict signing key: {exc}"
            ) from exc
        if not isinstance(loaded, Ed25519PrivateKey):
            raise VerdictSigningKeyError(
                f"Expected Ed25519PrivateKey, got {type(loaded).__name__}"
            )
        return loaded

    try:
        raw_bytes = base64.b64decode(text, validate=True)
        if len(raw_bytes) == 32:
            return Ed25519PrivateKey.from_private_bytes(raw_bytes)
        if len(raw_bytes) == 64:
            return Ed25519PrivateKey.from_private_bytes(raw_bytes[:32])
    except Exception as exc:
        raise VerdictSigningKeyError(
            f"Failed to decode Ed25519 private key from base64: {exc}"
        ) from exc

    raise VerdictSigningKeyError(
        "Unsupported Ed25519 private key format (expected PKCS#8 PEM, Vault JSON, "
        "or 32-byte base64)"
    )


def resolve_signing_key_path(
    *,
    signing_key_file: str | Path | None = None,
    environment: str | None = None,
    vault_secrets_dir: str | Path | None = None,
) -> Path:
    """Resolve the verdict Ed25519 signing key path for prod (Vault) or dev (secrets/).

    Resolution order:
    1. Explicit ``signing_key_file`` argument or ``VERDICT_SIGNING_KEY_FILE`` env var.
    2. In ``ENVIRONMENT=prod``: Vault Agent rendered files under ``VAULT_SECRETS_DIR``
       (``signing/guardian/private.pem`` or ``signing/guardian/private.json``).
    3. Outside ``prod`` (``dev``): Docker secret ``/run/secrets/verdict_signing_key``
       or repo-local ``secrets/verdict_signing_key.pem``.
    """
    if signing_key_file is not None and str(signing_key_file).strip():
        return Path(signing_key_file)

    env_mode = (
        (environment if environment is not None else os.getenv("ENVIRONMENT", "dev"))
        .strip()
        .lower()
    )

    if (
        env_mode != "prod"
        or vault_secrets_dir is None
        or not str(vault_secrets_dir).strip()
    ):
        env_override = os.getenv("VERDICT_SIGNING_KEY_FILE", "").strip()
        if env_override:
            return Path(env_override)

    if env_mode == "prod":
        vault_dir = Path(
            str(vault_secrets_dir).strip()
            if vault_secrets_dir is not None and str(vault_secrets_dir).strip()
            else os.getenv("VAULT_SECRETS_DIR", "/vault/secrets").strip()
            or "/vault/secrets"
        )
        candidates = (
            vault_dir / "signing" / "guardian" / "private.pem",
            vault_dir / "signing" / "guardian" / "private.json",
        )
        for path in candidates:
            if path.is_file() and path.stat().st_size > 0:
                return path
        return candidates[0]

    docker_secret = Path("/run/secrets/verdict_signing_key")
    if docker_secret.is_file() and docker_secret.stat().st_size > 0:
        return docker_secret

    root = find_project_root()
    if root is not None:
        local_secret = root / "secrets" / "verdict_signing_key.pem"
        if local_secret.is_file() and local_secret.stat().st_size > 0:
            return local_secret
        return local_secret

    return Path("secrets/verdict_signing_key.pem")


class VerdictSigner:
    """Ed25519 signer for ``telemetry-confirmation`` verdicts with mtime hot-reload."""

    def __init__(
        self,
        *,
        signing_key: Ed25519PrivateKey | None = None,
        signing_key_file: str | Path | None = None,
        environment: str | None = None,
        vault_secrets_dir: str | Path | None = None,
    ) -> None:
        self._fixed_key = signing_key
        self._signing_key_file = signing_key_file
        self._environment = environment
        self._vault_secrets_dir = vault_secrets_dir
        self._cached_key: Ed25519PrivateKey | None = None
        self._cached_stamp: tuple[Path, int, int] | None = None

    def _get_key(self) -> Ed25519PrivateKey:
        if self._fixed_key is not None:
            return self._fixed_key

        path = resolve_signing_key_path(
            signing_key_file=self._signing_key_file,
            environment=self._environment,
            vault_secrets_dir=self._vault_secrets_dir,
        )
        if not path.is_file():
            raise VerdictSigningKeyError(
                f"Verdict Ed25519 signing key file not found: {path}"
            )
        st = path.stat()
        stamp = (path, st.st_mtime_ns, st.st_size)
        if self._cached_key is not None and self._cached_stamp == stamp:
            return self._cached_key

        key = load_ed25519_private_key(path.read_text(encoding="utf-8"))
        self._cached_key = key
        self._cached_stamp = stamp
        return key

    def sign_canonical(self, canonical_body: Mapping[str, Any]) -> tuple[str, str]:
        """Return ``(sig_b64, sig_hash)`` over sorted compact JSON of body."""
        canonical_bytes = json.dumps(
            canonical_body, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        sig_bytes = self._get_key().sign(canonical_bytes)
        sig = base64.b64encode(sig_bytes).decode("ascii")
        sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
        return sig, sig_hash


_DEFAULT_SIGNER: VerdictSigner | None = None


def default_verdict_signer() -> VerdictSigner:
    """Process-wide default signer resolving Vault (prod) or local secrets (dev)."""
    global _DEFAULT_SIGNER
    if _DEFAULT_SIGNER is None:
        _DEFAULT_SIGNER = VerdictSigner()
    return _DEFAULT_SIGNER


def build_confirmation_verdict(
    *,
    device_id: str,
    trusted: bool,
    reading_id: str | None = None,
    trust: float | None = None,
    reasons: Sequence[str] = (),
    verdict_id: str | None = None,
    issued_at: datetime | None = None,
    ttl_seconds: int | None = None,
    signer: VerdictSigner | None = None,
) -> str:
    """Build and Ed25519-sign one per-reading ``telemetry-confirmation`` verdict.

    Payload fields:
    ``verdict_id``, ``reading_id``, ``sig_hash``, ``device_id``, ``state``,
    ``trusted``, ``trust``, ``reasons``, ``issued_at``, ``expires_at``, ``sig``.
    """
    resolved_verdict_id = verdict_id or f"v-{uuid4().hex[:6]}"
    resolved_reading_id = reading_id or f"r-{device_id}-{uuid4().hex[:4]}"
    state = "TRUSTED" if trusted else "UNTRUSTED"
    if trust is None:
        resolved_trust = DEFAULT_TRUSTED_SCORE if trusted else DEFAULT_UNTRUSTED_SCORE
    else:
        resolved_trust = round(max(0.0, min(1.0, float(trust))), 2)
    resolved_reasons = [] if trusted else list(reasons)

    issued_dt = (
        issued_at.astimezone(UTC)
        if issued_at is not None and issued_at.tzinfo is not None
        else (
            issued_at.replace(tzinfo=UTC)
            if issued_at is not None
            else datetime.now(UTC)
        )
    )
    resolved_ttl = (
        int(os.getenv("VERDICT_TTL_SECONDS", str(DEFAULT_VERDICT_TTL_SECONDS)))
        if ttl_seconds is None
        else int(ttl_seconds)
    )
    expires_dt = issued_dt + timedelta(seconds=resolved_ttl)

    issued_str = issued_dt.strftime(_ISO_Z_FMT)
    expires_str = expires_dt.strftime(_ISO_Z_FMT)

    canonical_body = {
        "device_id": device_id,
        "expires_at": expires_str,
        "issued_at": issued_str,
        "reading_id": resolved_reading_id,
        "reasons": resolved_reasons,
        "state": state,
        "trust": resolved_trust,
        "verdict_id": resolved_verdict_id,
    }
    active_signer = signer if signer is not None else default_verdict_signer()
    sig, sig_hash = active_signer.sign_canonical(canonical_body)

    payload = {
        "verdict_id": resolved_verdict_id,
        "reading_id": resolved_reading_id,
        "sig_hash": sig_hash,
        "device_id": device_id,
        "state": state,
        "trusted": bool(trusted),
        "trust": resolved_trust,
        "reasons": resolved_reasons,
        "issued_at": issued_str,
        "expires_at": expires_str,
        "sig": sig,
    }
    return json.dumps(payload, separators=(",", ":"))


def verify_confirmation_verdict(
    verdict: str | Mapping[str, Any], public_key: Ed25519PublicKey
) -> bool:
    """Verify ``sig_hash`` and Ed25519 ``sig`` over the canonical 8-field body."""
    data = json.loads(verdict) if isinstance(verdict, str) else dict(verdict)
    sig = data.get("sig")
    sig_hash = data.get("sig_hash")
    if not isinstance(sig, str) or not isinstance(sig_hash, str):
        return False
    if hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16] != sig_hash:
        return False
    if any(field not in data for field in _CANONICAL_FIELDS):
        return False

    canonical_body = {field: data[field] for field in _CANONICAL_FIELDS}
    canonical_bytes = json.dumps(
        canonical_body, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    try:
        public_key.verify(base64.b64decode(sig), canonical_bytes)
    except (InvalidSignature, ValueError):
        return False
    return True


class EncryptKeyedJwe(ProcessFunction):
    """Encrypt keyed ``(kafka_key, payload)`` rows with a Vault public key in prod.

    Defaults to ``peer="twin"`` so ``telemetry-confirmation`` verdicts are encrypted
    with the Digital Twin's public key (``comm/twin/guardian/public.json``) when
    ``ENVIRONMENT=prod`` and confirmation encryption is enabled.
    """

    def __init__(
        self,
        *,
        vault_secrets_dir: str | None = None,
        peer: str | None = None,
        environment: str | None = None,
        encrypt_enabled: bool | None = None,
        alg: str | None = None,
        enc: str | None = None,
    ) -> None:
        super().__init__()
        self._vault_secrets_dir = vault_secrets_dir
        self._peer = peer
        self._environment = environment
        self._encrypt_enabled = encrypt_enabled
        self._alg = alg
        self._enc = enc

    def open(self, runtime_context) -> None:
        self._keyring: VaultJweKeyRing | None = None
        self._active_peer = (
            (
                self._peer
                if self._peer is not None
                else os.getenv("CONFIRMATION_JWE_PEER", "twin")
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
            "JWE_ENCRYPT_CONFIRMATION",
            default_enabled=True,
        ):
            return
        self._keyring = build_jwe_keyring(self._vault_secrets_dir)

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row, ctx: ProcessFunction.Context
    ) -> Iterator[Row]:
        kafka_key = cast(str, value[0])
        payload = cast(str, value[1])
        if self._keyring is None:
            yield Row(kafka_key, payload)
            return

        encrypted = self._keyring.encrypt_for_peer(
            payload,
            peer=self._active_peer,
            alg=self._alg,
            enc=self._active_enc,
        )
        yield Row(kafka_key, encrypted)
