#!/usr/bin/env python3
"""Rotate every communication key pair. Run every 24 h. Exit code 1 on any failure."""

import hashlib
import json
import logging
import os
import secrets
import sys
import time
import urllib.request

import hvac
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

log = logging.getLogger("key-rotation")
SERVICES = ("guardian", "twin", "brain")
PAIRS = [(a, b) for a in SERVICES for b in SERVICES if a != b]
KEY_SIZE = int(os.getenv("ROTATION_KEY_SIZE", "4096"))
OVERLAP = int(os.getenv("ROTATION_OVERLAP_SECONDS", "3600"))


def new_keypair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=KEY_SIZE)
    priv = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    pub = (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode()
    )
    return priv, pub


def rotate_pair(c, owner, peer, overlap):
    priv, pub = new_keypair()
    now = int(time.time())
    kid = f"{owner}-{peer}-{now}-{secrets.token_hex(4)}"
    base = f"comm/{owner}/{peer}"
    kv = c.secrets.kv.v2
    # 1) public key first: peers can verify the new key immediately
    kv.create_or_update_secret(
        f"{base}/public",
        {
            "public_key": pub,
            "kid": kid,
            "created_at": now,
            "fingerprint": hashlib.sha256(pub.encode()).hexdigest(),
        },
        mount_point="secret",
    )
    # 2) private key: the owner switches to it only after the overlap window
    kv.create_or_update_secret(
        f"{base}/private",
        {"private_key": priv, "kid": kid, "active_after": now + overlap},
        mount_point="secret",
    )


def alert(message: str) -> None:
    log.error(message)
    url = os.getenv("ALERT_WEBHOOK_URL")
    if url:
        try:
            req = urllib.request.Request(
                url,
                json.dumps({"text": message}).encode(),
                {"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=10)
        except Exception:
            log.exception("alert webhook failed")


def rotate_all(c, overlap=None) -> list:
    overlap = OVERLAP if overlap is None else overlap
    failures = []
    for owner, peer in PAIRS:
        try:
            rotate_pair(c, owner, peer, overlap)
            log.info("rotated %s->%s", owner, peer)
        except Exception as exc:  # one failing pair must not block the others
            failures.append(f"{owner}->{peer}: {exc}")
    if failures:
        alert("Key rotation failed for: " + "; ".join(failures))
    return failures


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        c = hvac.Client(
            url=os.environ["VAULT_ADDR"], verify=os.getenv("VAULT_CACERT", True)
        )
        c.auth.approle.login(
            role_id=os.environ["ROTATOR_ROLE_ID"],
            secret_id=os.environ["ROTATOR_SECRET_ID"],
        )
    except Exception as exc:
        alert(f"Key rotation could not authenticate to Vault: {exc}")
        return 1
    return 1 if rotate_all(c) else 0


if __name__ == "__main__":
    sys.exit(main())
