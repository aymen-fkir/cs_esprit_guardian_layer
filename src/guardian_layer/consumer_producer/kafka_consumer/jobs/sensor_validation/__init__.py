"""Sensor-validation PyFlink job (JWE, signature, metadata enrichment, transform).

Pipeline stages:
1. ``DecryptJwe``: verifies and decrypts inbound JWE telemetry in ``prod``.
2. ``ParseJson``: guarantees valid JSON objects with a string ``device_id``.
3. ``VerifySignature``: optional Ed25519 signature check via Vault or MCP keys.
4. ``DeviceEnrichment``: joins keyed events with broadcast ``devices-metadata``.
5. ``EnrichAndTransform``: maps and validates payloads into ``Sensor`` JSON.
6. ``EncryptJwe``: encrypts outbound validated telemetry for internal consumers.
"""

from ...shared.dlq import REJECTED, reject
from .auth import (
    CompositeKeyProvider,
    DeviceKeyProvider,
    Ed25519SignatureVerifier,
    KeyProvider,
    VaultFileKeyProvider,
    parse_ed25519_public_key,
)
from .constants import DEVICE_METADATA
from .crypto import (
    JweDecryptionError,
    JweFormatError,
    JweKeyUnavailableError,
    PrivateJweKey,
    PublicJweKey,
    VaultJweKeyRing,
    decrypt_jwe_with_candidates,
    encrypt_jwe,
    load_jwe_private_key,
    load_jwe_public_key,
    parse_jwe_parts,
)
from .helpers import (
    CachedMetadataProvider,
    build_jwe_keyring,
    env_flag,
    fetch_metadata,
    is_truthy,
    jwe_is_active,
    metadata_source,
    raw_source,
)
from .operators import (
    DecryptJwe,
    DeviceEnrichment,
    EncryptJwe,
    EnrichAndTransform,
    ParseJson,
    PersistProcessedReadings,
    TransformTwin,
    VerifySignature,
    sensor_to_processed_record,
)

__all__ = [
    "CachedMetadataProvider",
    "CompositeKeyProvider",
    "DEVICE_METADATA",
    "DecryptJwe",
    "DeviceEnrichment",
    "DeviceKeyProvider",
    "Ed25519SignatureVerifier",
    "EncryptJwe",
    "EnrichAndTransform",
    "JweDecryptionError",
    "JweFormatError",
    "JweKeyUnavailableError",
    "KeyProvider",
    "ParseJson",
    "PersistProcessedReadings",
    "PrivateJweKey",
    "PublicJweKey",
    "REJECTED",
    "TransformTwin",
    "VaultFileKeyProvider",
    "VaultJweKeyRing",
    "VerifySignature",
    "build_jwe_keyring",
    "decrypt_jwe_with_candidates",
    "encrypt_jwe",
    "env_flag",
    "fetch_metadata",
    "is_truthy",
    "jwe_is_active",
    "load_jwe_private_key",
    "load_jwe_public_key",
    "metadata_source",
    "parse_ed25519_public_key",
    "parse_jwe_parts",
    "raw_source",
    "reject",
    "sensor_to_processed_record",
]
