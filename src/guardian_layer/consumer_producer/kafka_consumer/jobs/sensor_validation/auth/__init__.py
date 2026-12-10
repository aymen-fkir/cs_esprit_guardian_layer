"""Ed25519 public-key resolution and payload signature verification."""

from .key_parsing import parse_ed25519_public_key
from .key_providers import (
    CompositeKeyProvider,
    DeviceKeyProvider,
    KeyProvider,
    VaultFileKeyProvider,
)
from .verifier import Ed25519SignatureVerifier

__all__ = [
    "CompositeKeyProvider",
    "DeviceKeyProvider",
    "Ed25519SignatureVerifier",
    "KeyProvider",
    "VaultFileKeyProvider",
    "parse_ed25519_public_key",
]
