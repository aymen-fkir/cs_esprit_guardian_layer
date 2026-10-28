#!/usr/bin/env python3
"""Idempotent Vault setup for issue #111. Needs VAULT_ADDR and an admin VAULT_TOKEN."""

import os
import pathlib

import hvac

POLICY_DIR = pathlib.Path(__file__).parent / "policies"
ROLES = ("guardian-app", "twin-app", "brain-app", "rotator")
AUDIT_LOG = os.getenv("VAULT_AUDIT_LOG", "/vault/logs/audit.log")


def setup(c: hvac.Client, audit_log: str = AUDIT_LOG) -> None:
    if "approle/" not in c.sys.list_auth_methods()["data"]:
        c.sys.enable_auth_method("approle")
    if "secret/" not in c.sys.list_mounted_secrets_engines()["data"]:
        c.sys.enable_secrets_engine("kv", path="secret", options={"version": "2"})
    c.secrets.kv.v2.configure(max_versions=5, mount_point="secret")
    if "file/" not in c.sys.list_enabled_audit_devices()["data"]:
        c.sys.enable_audit_device("file", options={"file_path": audit_log}, path="file")
    for role in ROLES:
        c.sys.create_or_update_policy(role, (POLICY_DIR / f"{role}.hcl").read_text())
        c.auth.approle.create_or_update_approle(
            role,
            token_policies=[role],
            token_ttl="15m",
            token_max_ttl="1h",
            secret_id_ttl="24h",
        )


def approle_client(admin: hvac.Client, role: str) -> hvac.Client:
    """Client authenticated as `role` (secret_id generated on the fly)."""
    role_id = admin.auth.approle.read_role_id(role)["data"]["role_id"]
    secret_id = admin.auth.approle.generate_secret_id(role)["data"]["secret_id"]
    c = hvac.Client(url=admin.url, verify=admin.session.verify)
    c.auth.approle.login(role_id=role_id, secret_id=secret_id)
    return c


if __name__ == "__main__":
    admin = hvac.Client(
        url=os.environ["VAULT_ADDR"],
        token=os.environ["VAULT_TOKEN"],
        verify=os.getenv("VAULT_CACERT", True),
    )
    setup(admin)
    for r in ROLES:
        print(r, "role_id =", admin.auth.approle.read_role_id(r)["data"]["role_id"])
