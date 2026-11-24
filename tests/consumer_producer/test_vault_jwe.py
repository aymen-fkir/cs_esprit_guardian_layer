"""Tests for Vault JWE verification, decryption, encryption, and Flink operators."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa, x25519

from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import (
    REJECTED,
    DecryptJwe,
    EncryptJwe,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.jwe import (
    JweDecryptionError,
    JweFormatError,
    JweKeyUnavailableError,
    VaultJweKeyRing,
    decrypt_jwe_with_candidates,
    encrypt_jwe,
    load_jwe_private_key,
    load_jwe_public_key,
    parse_jwe_parts,
)
from guardian_layer.orchestrator import Orchestrator


def _rsa_pems(key_size: int = 2048) -> tuple[str, str]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
    priv_pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = (
        priv.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    return priv_pem, pub_pem


def _x25519_pems() -> tuple[str, str]:
    priv = x25519.X25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = (
        priv.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    return priv_pem, pub_pem


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_directional_channel(
    vault_dir: Path,
    *,
    sender: str,
    receiver: str,
    priv_pem: str,
    pub_pem: str,
    kid: str = "k-1",
    fmt: str = "rotate_keys_json",
    active_after: float = 0.0,
) -> tuple[Path, Path]:
    """Write ``comm/<receiver>/<sender>/{private,public}`` in Vault layout."""
    channel_dir = vault_dir / "comm" / receiver / sender
    channel_dir.mkdir(parents=True, exist_ok=True)

    if fmt == "pem":
        priv_path = channel_dir / "private.pem"
        pub_path = channel_dir / "public.pem"
        priv_path.write_text(priv_pem, encoding="utf-8")
        pub_path.write_text(pub_pem, encoding="utf-8")
        return priv_path, pub_path

    if fmt == "generate_keys_json":
        priv_path = channel_dir / "private.json"
        pub_path = channel_dir / "public.json"
        _write_json(priv_path, {"data": {"key": priv_pem}})
        _write_json(pub_path, {"data": {"key": pub_pem}})
        return priv_path, pub_path

    priv_path = channel_dir / "private.json"
    pub_path = channel_dir / "public.json"
    _write_json(
        priv_path,
        {
            "data": {
                "private_key": priv_pem,
                "kid": kid,
                "active_after": active_after,
            }
        },
    )
    _write_json(
        pub_path,
        {
            "data": {
                "public_key": pub_pem,
                "kid": kid,
                "fingerprint": hashlib.sha256(pub_pem.encode("utf-8")).hexdigest(),
                "active_after": active_after,
            }
        },
    )
    return priv_path, pub_path


def test_jwe_rsa4096_roundtrip_twin_to_guardian_and_guardian_to_brain(tmp_path: Path):
    twin_to_guardian_priv, twin_to_guardian_pub = _rsa_pems(key_size=4096)
    guardian_to_brain_priv, guardian_to_brain_pub = _rsa_pems(key_size=2048)

    # Guardian reads ONLY its 4 Vault paths:
    # - comm/guardian/twin/private (decrypt from twin)
    # - comm/brain/guardian/public (encrypt to brain)
    _write_directional_channel(
        tmp_path,
        sender="twin",
        receiver="guardian",
        priv_pem=twin_to_guardian_priv,
        pub_pem=twin_to_guardian_pub,
        kid="t2g-v1",
    )
    (tmp_path / "comm" / "guardian" / "twin" / "public.json").unlink()

    _write_directional_channel(
        tmp_path,
        sender="guardian",
        receiver="brain",
        priv_pem=guardian_to_brain_priv,
        pub_pem=guardian_to_brain_pub,
        kid="g2b-v1",
    )
    (tmp_path / "comm" / "brain" / "guardian" / "private.json").unlink()

    guardian_ring = VaultJweKeyRing(tmp_path, poll_interval_s=0.0)
    telemetry = json.dumps({"device_id": "z1-wl1", "value": 4.25})

    # Twin encrypts for Guardian with public key; Guardian decrypts with
    # comm/guardian/twin/private.
    token_from_twin = encrypt_jwe(
        telemetry,
        load_jwe_public_key(twin_to_guardian_pub),
        kid="t2g-v1",
        alg="RSA-OAEP-256",
        enc="A256GCM",
    )
    assert guardian_ring.decrypt_from_peer(token_from_twin, peer="twin") == telemetry

    # Also support RSA-OAEP + A256CBC-HS512
    token_cbc = encrypt_jwe(
        telemetry,
        load_jwe_public_key(twin_to_guardian_pub),
        kid="t2g-v1",
        alg="RSA-OAEP",
        enc="A256CBC-HS512",
    )
    assert guardian_ring.decrypt_from_peer(token_cbc, peer="twin") == telemetry

    # Guardian encrypts for Brain using comm/brain/guardian/public
    token_to_brain = guardian_ring.encrypt_for_peer(telemetry, peer="brain")
    assert len(token_to_brain.split(".")) == 5

    # Brain decrypts using its matching private key
    parsed_items, _ = parse_jwe_parts(token_to_brain)
    decrypted_by_brain = decrypt_jwe_with_candidates(
        parsed_items,
        [("g2b-v1", load_jwe_private_key(guardian_to_brain_priv))],
    ).decode("utf-8")
    assert decrypted_by_brain == telemetry


@pytest.mark.parametrize(
    ("alg", "enc"),
    [
        ("ECDH-ES+A256KW", "A256GCM"),
        ("ECDH-ES", "A256GCM"),
        ("ECDH-ES+A128KW", "A128CBC-HS256"),
    ],
)
def test_jwe_x25519_generate_keys_json_roundtrip(tmp_path: Path, alg: str, enc: str):
    priv_pem, pub_pem = _x25519_pems()
    _write_directional_channel(
        tmp_path,
        sender="twin",
        receiver="guardian",
        priv_pem=priv_pem,
        pub_pem=pub_pem,
        fmt="generate_keys_json",
    )

    ring = VaultJweKeyRing(tmp_path, poll_interval_s=0.0)
    payload = '{"device_id":"z2-aq1","value":42}'
    token = encrypt_jwe(
        payload,
        load_jwe_public_key(pub_pem),
        alg=alg,
        enc=enc,
    )
    assert ring.decrypt_from_peer(token, peer="twin") == payload


def test_jwe_flattened_json_and_wrapper_formats(tmp_path: Path):
    priv_pem, pub_pem = _rsa_pems()
    _write_directional_channel(
        tmp_path,
        sender="brain",
        receiver="guardian",
        priv_pem=priv_pem,
        pub_pem=pub_pem,
        fmt="pem",
    )

    ring = VaultJweKeyRing(tmp_path, poll_interval_s=0.0)
    compact = encrypt_jwe('{"ok":true}', load_jwe_public_key(pub_pem))
    p_hdr, p_ek, p_iv, p_ct, p_tag = compact.split(".")

    flattened = json.dumps(
        {
            "protected": p_hdr,
            "encrypted_key": p_ek,
            "iv": p_iv,
            "ciphertext": p_ct,
            "tag": p_tag,
        }
    )
    wrapped = json.dumps({"jwe": compact})
    assert ring.decrypt_from_peer(flattened, peer="brain") == '{"ok":true}'
    assert ring.decrypt_from_peer(wrapped, peer="brain") == '{"ok":true}'


def test_jwe_rejects_plaintext_tampering_and_wrong_key(tmp_path: Path):
    priv_pem, pub_pem = _rsa_pems()
    _, wrong_pub_pem = _rsa_pems()
    _write_directional_channel(
        tmp_path,
        sender="twin",
        receiver="guardian",
        priv_pem=priv_pem,
        pub_pem=pub_pem,
    )
    ring = VaultJweKeyRing(tmp_path, poll_interval_s=0.0)

    with pytest.raises(JweFormatError):
        ring.decrypt_from_peer('{"device_id":"z1-wl1","value":1.0}', peer="twin")

    token = encrypt_jwe('{"device_id":"z1-wl1"}', load_jwe_public_key(pub_pem))
    parts = token.split(".")
    # Corrupt the first character of the authentication tag. Not the last one: a
    # 16-byte tag is 22 base64url chars and the last char holds only 2 real bits,
    # so swapping "A" <-> "B" there can change padding bits only and decode to the
    # same tag (the test then failed at random).
    corrupt_char = "A" if parts[4][0] != "A" else "B"
    tampered = ".".join([*parts[:4], corrupt_char + parts[4][1:]])
    with pytest.raises(JweDecryptionError):
        ring.decrypt_from_peer(tampered, peer="twin")

    wrong_key_token = encrypt_jwe(
        '{"device_id":"z1-wl1"}', load_jwe_public_key(wrong_pub_pem)
    )
    with pytest.raises(JweDecryptionError):
        ring.decrypt_from_peer(wrong_key_token, peer="twin")


def test_jwe_rotation_grace_overlap_and_fingerprint_check(tmp_path: Path):
    priv1, pub1 = _rsa_pems()
    priv2, pub2 = _rsa_pems()
    priv_path, pub_path = _write_directional_channel(
        tmp_path,
        sender="twin",
        receiver="guardian",
        priv_pem=priv1,
        pub_pem=pub1,
        kid="kid-1",
    )

    ring = VaultJweKeyRing(
        tmp_path, poll_interval_s=0.0, min_refresh_s=0.0, rotation_grace_s=3600.0
    )
    old_token = encrypt_jwe('{"seq":1}', load_jwe_public_key(pub1), kid="kid-1")
    assert ring.decrypt_from_peer(old_token, peer="twin") == '{"seq":1}'

    # Rotate keys on disk with explicit mtime bump
    prev_priv_st = priv_path.stat()
    _write_json(priv_path, {"data": {"private_key": priv2, "kid": "kid-2"}})
    os.utime(
        priv_path,
        ns=(prev_priv_st.st_atime_ns, prev_priv_st.st_mtime_ns + 1_000_000_000),
    )

    new_token = encrypt_jwe('{"seq":2}', load_jwe_public_key(pub2), kid="kid-2")
    assert ring.decrypt_from_peer(new_token, peer="twin") == '{"seq":2}'
    assert ring.decrypt_from_peer(old_token, peer="twin") == '{"seq":1}'

    # Encrypted output in comm/twin/guardian/public vs comm/guardian/twin/private
    _, peer_pub = _rsa_pems()
    _write_json(
        tmp_path / "comm" / "twin" / "guardian" / "public.json",
        {
            "data": {
                "public_key": peer_pub,
                "kid": "kid-2",
                "fingerprint": "0" * 64,
            }
        },
    )
    with pytest.raises(JweKeyUnavailableError):
        ring.encrypt_for_peer("secret", peer="twin")


def test_decrypt_jwe_process_function_only_active_in_prod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    priv_pem, pub_pem = _rsa_pems()
    _write_directional_channel(
        tmp_path,
        sender="twin",
        receiver="guardian",
        priv_pem=priv_pem,
        pub_pem=pub_pem,
    )
    ctx: Any = None
    plaintext = '{"device_id":"z1-wl1","value":2.5}'

    # Outside prod (dev): plaintext passes through even if JWE_DECRYPT=true
    monkeypatch.setenv("ENVIRONMENT", "dev")
    monkeypatch.setenv("JWE_DECRYPT", "true")
    dev_op = DecryptJwe(vault_secrets_dir=str(tmp_path), peer="twin")
    dev_op.open(ctx)
    assert list(dev_op.process_element(plaintext, ctx)) == [plaintext]

    # Inside prod + JWE_DECRYPT=false: optional toggle disables decryption
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("JWE_DECRYPT", "false")
    opt_off = DecryptJwe(vault_secrets_dir=str(tmp_path), peer="twin")
    opt_off.open(ctx)
    assert list(opt_off.process_element(plaintext, ctx)) == [plaintext]

    # Inside prod + JWE_DECRYPT=true: verifies JWE encryption & decrypts
    monkeypatch.setenv("JWE_DECRYPT", "true")
    prod_op = DecryptJwe(vault_secrets_dir=str(tmp_path), peer="twin")
    prod_op.open(ctx)

    token = encrypt_jwe(plaintext, load_jwe_public_key(pub_pem))
    assert list(prod_op.process_element(token, ctx)) == [plaintext]

    # Plaintext telemetry in prod must fail JWE verification to DLQ
    rejected_plain = list(prod_op.process_element(plaintext, ctx))
    assert len(rejected_plain) == 1
    assert isinstance(rejected_plain[0], tuple)
    tag, err_json = rejected_plain[0]
    assert tag == REJECTED
    assert json.loads(err_json)["error_code"] == "E150_NOT_JWE"

    # Bad encryption key must route to DLQ with E151_JWE_DECRYPT_FAILED
    _, wrong_pub = _rsa_pems()
    wrong_token = encrypt_jwe(plaintext, load_jwe_public_key(wrong_pub))
    rejected_bad = list(prod_op.process_element(wrong_token, ctx))
    assert len(rejected_bad) == 1
    assert isinstance(rejected_bad[0], tuple)
    tag, err_json = rejected_bad[0]
    assert tag == REJECTED
    assert json.loads(err_json)["error_code"] == "E151_JWE_DECRYPT_FAILED"


def test_decrypt_jwe_raises_when_vault_key_missing_in_prod(tmp_path: Path):
    _, pub_pem = _rsa_pems()
    token = encrypt_jwe('{"device_id":"z1-wl1"}', load_jwe_public_key(pub_pem))
    ctx: Any = None
    op = DecryptJwe(
        vault_secrets_dir=str(tmp_path),
        peer="twin",
        environment="prod",
        decrypt_enabled=True,
    )
    op.open(ctx)
    with pytest.raises(JweKeyUnavailableError):
        list(op.process_element(token, ctx))


def test_encrypt_jwe_process_function_and_orchestrator_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    g_twin_priv, g_twin_pub = _rsa_pems()
    g_brain_priv, g_brain_pub = _rsa_pems()

    # Guardian reads comm/guardian/twin/private + comm/brain/guardian/public
    _write_json(
        tmp_path / "comm" / "guardian" / "twin" / "private.json",
        {"data": {"private_key": g_twin_priv, "kid": "gt-1"}},
    )
    _write_json(
        tmp_path / "comm" / "brain" / "guardian" / "public.json",
        {
            "data": {
                "public_key": g_brain_pub,
                "kid": "bg-1",
                "fingerprint": hashlib.sha256(g_brain_pub.encode()).hexdigest(),
            }
        },
    )

    ctx: Any = None
    payload = '{"device_id":"z1-wl1","value":3.1}'

    # EncryptJwe is inactive in dev
    enc_dev = EncryptJwe(
        vault_secrets_dir=str(tmp_path),
        peer="brain",
        environment="dev",
        encrypt_enabled=True,
    )
    enc_dev.open(ctx)
    assert list(enc_dev.process_element(payload, ctx)) == [payload]

    # EncryptJwe active in prod with encrypt_enabled=True
    enc_prod = EncryptJwe(
        vault_secrets_dir=str(tmp_path),
        peer="brain",
        environment="prod",
        encrypt_enabled=True,
    )
    enc_prod.open(ctx)
    encrypted_out = list(enc_prod.process_element(payload, ctx))
    assert len(encrypted_out) == 1
    assert encrypted_out[0] != payload

    brain_priv_key = load_jwe_private_key(g_brain_priv)
    parsed_out, _ = parse_jwe_parts(encrypted_out[0])
    assert (
        decrypt_jwe_with_candidates(parsed_out, [("bg-1", brain_priv_key)]).decode(
            "utf-8"
        )
        == payload
    )

    # Orchestrator helpers + optional encrypted Kafka confirmation in prod
    monkeypatch.setenv("VAULT_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("VAULT_ENCRYPT_CONFIRMATIONS", "true")

    produced: list[dict[str, Any]] = []

    class _FakeProducer:
        def produce(self, topic: str, key: bytes, value: bytes) -> None:
            produced.append({"topic": topic, "key": key, "value": value})

        def poll(self, timeout: float) -> None:
            _ = timeout

    orch = Orchestrator(producer=_FakeProducer())  # type: ignore[arg-type]
    inbound = encrypt_jwe(payload, load_jwe_public_key(g_twin_pub), kid="gt-1")
    assert orch.decrypt_from_peer(inbound, peer="twin") == payload

    verdict = orch.publish_confirmation("z1-wl1", trusted=True, reading_id="r-jwe")
    assert verdict["state"] == "TRUSTED"
    assert len(produced) == 1
    wire_text = produced[0]["value"].decode("utf-8")
    assert len(wire_text.split(".")) == 5
    parsed_verdict, _ = parse_jwe_parts(wire_text)
    decrypted_verdict = json.loads(
        decrypt_jwe_with_candidates(parsed_verdict, [("bg-1", brain_priv_key)]).decode(
            "utf-8"
        )
    )
    assert decrypted_verdict["verdict_id"] == verdict["verdict_id"]
    assert decrypted_verdict["sig"] == verdict["sig"]
