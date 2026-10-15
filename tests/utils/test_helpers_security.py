# ruff: noqa: E501, B017
"""Tests de sécurité appliqués au vrai code de guardian_layer/utils/helpers.py (issue #20)."""
import os

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

from guardian_layer.utils.helpers import decrypt_data, load_private_key


def pem_of(key):
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def write_key(tmp_path, key, name="key.pem"):
    path = tmp_path / name
    path.write_bytes(pem_of(key))
    return str(path)


def encrypt(public_key, data, hash_alg=None):
    hash_alg = hash_alg or hashes.SHA256()
    return public_key.encrypt(
        data,
        padding.OAEP(mgf=padding.MGF1(algorithm=hash_alg), algorithm=hash_alg, label=None),
    )


@pytest.fixture(scope="module")
def key_a():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def key_b():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


# --- Cas nominal -----------------------------------------------------------
def test_roundtrip(tmp_path, key_a):
    loaded = load_private_key(write_key(tmp_path, key_a))
    msg = b'{"student_id": 42, "score": 17.5}'
    assert decrypt_data(encrypt(key_a.public_key(), msg), loaded) == msg


# --- F1 : payload corrompu -------------------------------------------------
def test_flipped_bit_rejected(key_a):
    raw = bytearray(encrypt(key_a.public_key(), b"secret"))
    raw[10] ^= 0x01
    with pytest.raises(Exception):
        decrypt_data(bytes(raw), key_a)


def test_truncated_rejected(key_a):
    raw = encrypt(key_a.public_key(), b"secret")
    with pytest.raises(Exception):
        decrypt_data(raw[:-5], key_a)


@pytest.mark.parametrize("garbage", [b"", b"abc", b"\x00" * 256, os.urandom(256)])
def test_garbage_rejected(key_a, garbage):
    with pytest.raises(Exception):
        decrypt_data(garbage, key_a)


def test_oversized_rejected(key_a):
    with pytest.raises(Exception):
        decrypt_data(os.urandom(5 * 1024 * 1024), key_a)


# --- F2 : mauvaise clé -----------------------------------------------------
def test_wrong_key_rejected(key_a, key_b):
    with pytest.raises(Exception):
        decrypt_data(encrypt(key_a.public_key(), b"secret"), key_b)


def test_wrong_key_errors_are_uniform(key_a, key_b):
    """Messages d'erreur distincts selon la cause = oracle de padding potentiel."""
    seen = set()
    for _ in range(5):
        try:
            decrypt_data(encrypt(key_a.public_key(), os.urandom(16)), key_b)
        except Exception as e:  # noqa: BLE001
            seen.add(type(e).__name__ + ":" + str(e))
    assert len(seen) == 1, seen


# --- F3 : mauvais hash -----------------------------------------------------
def test_sha1_payload_rejected(key_a):
    with pytest.raises(Exception):
        decrypt_data(encrypt(key_a.public_key(), b"secret", hashes.SHA1()), key_a)  # noqa: S303


# --- F4 : gestion des clés -------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason="Point d'amélioration (audit #20) : load_private_key renvoie None pour une clé non RSA au lieu de lever une erreur",
)
def test_non_rsa_key_does_not_return_silent_none(tmp_path):
    """Une clé non RSA doit lever une erreur, pas renvoyer None silencieusement."""
    ec_key = ec.generate_private_key(ec.SECP256R1())
    path = tmp_path / "ec.pem"
    path.write_bytes(pem_of(ec_key))
    try:
        result = load_private_key(str(path))
    except Exception:  # noqa: BLE001
        return
    assert result is not None, "load_private_key renvoie None pour une clé non RSA (au lieu de lever une erreur)"


def test_decrypt_with_none_key_fails_cleanly(key_a):
    """Si load_private_key renvoie None, decrypt_data doit échouer proprement."""
    with pytest.raises(Exception):
        decrypt_data(encrypt(key_a.public_key(), b"secret"), None)


def test_weak_key_size_rejected(tmp_path):
    weak = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    try:
        key = load_private_key(write_key(tmp_path, weak))
    except Exception:  # noqa: BLE001
        return
    assert key is None or key.key_size >= 2048, "Clé RSA-1024 acceptée sans contrôle de taille"


def test_missing_file_raises(tmp_path):
    with pytest.raises(Exception):
        load_private_key(str(tmp_path / "nope.pem"))


def test_invalid_pem_raises(tmp_path):
    path = tmp_path / "bad.pem"
    path.write_bytes(b"-----BEGIN PRIVATE KEY-----\ngarbage\n-----END PRIVATE KEY-----\n")
    with pytest.raises(Exception):
        load_private_key(str(path))
