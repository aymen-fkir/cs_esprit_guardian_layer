"""RFC 7516 JWE encryption, decryption, and Vault Agent key ring management."""

from .exceptions import (
    JweDecryptionError,
    JweFormatError,
    JweKeyUnavailableError,
)
from .jwe_codec import (
    PrivateJweKey,
    PublicJweKey,
    decrypt_jwe_with_candidates,
    encrypt_jwe,
    load_jwe_private_key,
    load_jwe_public_key,
    parse_jwe_parts,
)
from .jwe_keyring import VaultJweKeyRing

__all__ = [
    "JweDecryptionError",
    "JweFormatError",
    "JweKeyUnavailableError",
    "PrivateJweKey",
    "PublicJweKey",
    "VaultJweKeyRing",
    "decrypt_jwe_with_candidates",
    "encrypt_jwe",
    "load_jwe_private_key",
    "load_jwe_public_key",
    "parse_jwe_parts",
]
