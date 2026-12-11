"""Environment parsing and JWE configuration helpers."""

from __future__ import annotations

import os

from ..crypto.jwe_keyring import VaultJweKeyRing


def is_truthy(value: str | None, *, default: bool = False) -> bool:
    """Return True if a string environment value represents an enabled boolean."""
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes")


def env_flag(name: str, *, default: bool) -> bool:
    """Read a boolean environment variable with a default fallback."""
    return is_truthy(os.getenv(name), default=default)


def jwe_is_active(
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
    return is_truthy(os.getenv(env_var), default=default_enabled)


def build_jwe_keyring(vault_secrets_dir: str | None) -> VaultJweKeyRing:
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
