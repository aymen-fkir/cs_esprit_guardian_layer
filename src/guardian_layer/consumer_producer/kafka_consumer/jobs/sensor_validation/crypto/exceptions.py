"""JWE parsing, decryption, and key-availability exceptions."""

from __future__ import annotations


class JweFormatError(ValueError):
    """Raised when an input payload is not valid JWE."""


class JweDecryptionError(ValueError):
    """Raised when JWE decryption or integrity verification fails."""


class JweKeyUnavailableError(RuntimeError):
    """Raised when no usable Vault key file is present on disk yet."""
