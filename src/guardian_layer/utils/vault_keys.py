"""Key lookup helpers that stay compatible across rotations (issue #111)."""

import hashlib
import time


def _read(c, path, version=None):
    r = c.secrets.kv.v2.read_secret_version(
        path=path, version=version, mount_point="secret", raise_on_deleted_version=True
    )
    return r["data"]["data"], r["data"]["metadata"]["version"]


def _checked(data):
    """Return the public key PEM, or raise if it does not match its fingerprint."""
    digest = hashlib.sha256(data["public_key"].encode()).hexdigest()
    if digest != data.get("fingerprint"):
        raise ValueError(f"public key {data['kid']} failed integrity check")
    return data["public_key"]


def signing_key(c, owner, peer, now=None):
    """(kid, private PEM) that `owner` should use now towards `peer`."""
    now = time.time() if now is None else now
    path = f"comm/{owner}/{peer}/private"
    data, version = _read(c, path)
    if now < data["active_after"] and version > 1:
        data, _ = _read(c, path, version - 1)  # new key not yet adopted by peers
    return data["kid"], data["private_key"]


def verification_keys(c, owner, peer):
    """{kid: public PEM} that `peer` accepts for messages from `owner`.

    Covers the latest and the previous key version.
    """
    path = f"comm/{owner}/{peer}/public"
    data, version = _read(c, path)
    keys = {data["kid"]: _checked(data)}
    if version > 1:
        prev, _ = _read(c, path, version - 1)
        keys[prev["kid"]] = _checked(prev)
    return keys
