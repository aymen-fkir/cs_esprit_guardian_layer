"""RFC 7516 JWE encryption and decryption backed by Vault Agent key files."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac as std_hmac
import json
import os
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.primitives.asymmetric import ec, rsa, x25519
from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.concatkdf import ConcatKDFHash
from cryptography.hazmat.primitives.keywrap import aes_key_unwrap, aes_key_wrap

try:
    from guardian_layer.utils.logger import get_logger

    logger = get_logger(__name__)
except ImportError:
    import logging

    logger = logging.getLogger(__name__)

PrivateJweKey = rsa.RSAPrivateKey | x25519.X25519PrivateKey | ec.EllipticCurvePrivateKey
PublicJweKey = rsa.RSAPublicKey | x25519.X25519PublicKey | ec.EllipticCurvePublicKey


class JweFormatError(ValueError):
    """Raised when an input payload is not valid JWE."""


class JweDecryptionError(ValueError):
    """Raised when JWE decryption or integrity verification fails."""


class JweKeyUnavailableError(RuntimeError):
    """Raised when no usable Vault key file is present on disk yet."""


class _GcmSpec(NamedTuple):
    key_bytes: int


class _CbcHmacSpec(NamedTuple):
    key_bytes: int
    hash_name: str


_GCM_SPECS: dict[str, _GcmSpec] = {
    "A128GCM": _GcmSpec(16),
    "A192GCM": _GcmSpec(24),
    "A256GCM": _GcmSpec(32),
}

_CBC_HMAC_SPECS: dict[str, _CbcHmacSpec] = {
    "A128CBC-HS256": _CbcHmacSpec(32, "sha256"),
    "A192CBC-HS384": _CbcHmacSpec(48, "sha384"),
    "A256CBC-HS512": _CbcHmacSpec(64, "sha512"),
}

_ECDH_KW_BITS: dict[str, int] = {
    "ECDH-ES+A128KW": 128,
    "ECDH-ES+A192KW": 192,
    "ECDH-ES+A256KW": 256,
}

_EC_CURVES: dict[str, ec.EllipticCurve] = {
    "P-256": ec.SECP256R1(),
    "P-384": ec.SECP384R1(),
    "P-521": ec.SECP521R1(),
}

_EC_CRV_NAMES: dict[str, str] = {
    "secp256r1": "P-256",
    "secp384r1": "P-384",
    "secp521r1": "P-521",
}


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    if not isinstance(text, str):
        raise JweFormatError("base64url field must be a string")
    padded = text + ("=" * (-len(text) % 4))
    try:
        return base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError) as exc:
        raise JweFormatError(f"invalid base64url encoding: {exc}") from exc


def _int_from_b64u(text: str) -> int:
    return int.from_bytes(_b64u_decode(text), "big")


def _b64u_from_int(val: int, length: int) -> str:
    return _b64u_encode(val.to_bytes(length, "big"))


def _len_prefix(data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + data


def _enc_key_bits(enc: str) -> int:
    if enc in _GCM_SPECS:
        return _GCM_SPECS[enc].key_bytes * 8
    if enc in _CBC_HMAC_SPECS:
        return _CBC_HMAC_SPECS[enc].key_bytes * 8
    raise JweDecryptionError(f"Unsupported JWE enc algorithm: {enc!r}")


def _concat_kdf(
    shared_secret: bytes, alg_id: str, key_bits: int, header: dict[str, Any]
) -> bytes:
    apu = _b64u_decode(header["apu"]) if "apu" in header else b""
    apv = _b64u_decode(header["apv"]) if "apv" in header else b""
    otherinfo = (
        _len_prefix(alg_id.encode("ascii"))
        + _len_prefix(apu)
        + _len_prefix(apv)
        + struct.pack(">I", key_bits)
    )
    return ConcatKDFHash(
        algorithm=hashes.SHA256(),
        length=key_bits // 8,
        otherinfo=otherinfo,
    ).derive(shared_secret)


def _jwk_to_public_key(jwk: dict[str, Any]) -> PublicJweKey:
    kty = jwk.get("kty")
    if kty == "OKP" and jwk.get("crv") == "X25519":
        return x25519.X25519PublicKey.from_public_bytes(_b64u_decode(jwk["x"]))
    if kty == "EC":
        crv_name = jwk.get("crv", "")
        curve = _EC_CURVES.get(crv_name)
        if curve is None:
            raise JweDecryptionError(f"Unsupported EC curve: {crv_name!r}")
        numbers = ec.EllipticCurvePublicNumbers(
            _int_from_b64u(jwk["x"]),
            _int_from_b64u(jwk["y"]),
            curve,
        )
        return numbers.public_key()
    if kty == "RSA":
        numbers = rsa.RSAPublicNumbers(
            _int_from_b64u(jwk["e"]), _int_from_b64u(jwk["n"])
        )
        return numbers.public_key()
    raise JweDecryptionError(f"Unsupported JWK key type: {kty!r}")


def _public_key_to_jwk(key: PublicJweKey) -> dict[str, Any]:
    if isinstance(key, x25519.X25519PublicKey):
        raw = key.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        return {"kty": "OKP", "crv": "X25519", "x": _b64u_encode(raw)}
    if isinstance(key, ec.EllipticCurvePublicKey):
        crv = _EC_CRV_NAMES.get(key.curve.name)
        if crv is None:
            raise JweDecryptionError(f"Unsupported EC curve: {key.curve.name!r}")
        coord_size = (key.curve.key_size + 7) // 8
        nums = key.public_numbers()
        return {
            "kty": "EC",
            "crv": crv,
            "x": _b64u_from_int(nums.x, coord_size),
            "y": _b64u_from_int(nums.y, coord_size),
        }
    raise JweDecryptionError(
        f"Key type {type(key).__name__} cannot export ephemeral JWK"
    )


def load_jwe_private_key(raw_key: str) -> PrivateJweKey:
    """Parse an RSA, X25519, or EC private key from PEM (or PKCS8 DER base64)."""
    text = raw_key.strip()
    if not text:
        raise ValueError("empty private key")
    if text.startswith("-----BEGIN "):
        loaded = serialization.load_pem_private_key(text.encode("utf-8"), password=None)
    else:
        der = base64.b64decode(text, validate=True)
        loaded = serialization.load_der_private_key(der, password=None)
    if not isinstance(
        loaded, (rsa.RSAPrivateKey, x25519.X25519PrivateKey, ec.EllipticCurvePrivateKey)
    ):
        raise ValueError(f"Unsupported private key type: {type(loaded).__name__}")
    return loaded


def load_jwe_public_key(raw_key: str) -> PublicJweKey:
    """Parse an RSA, X25519, or EC public key from PEM, DER base64, or JWK JSON."""
    text = raw_key.strip()
    if not text:
        raise ValueError("empty public key")
    if text.startswith("{"):
        return _jwk_to_public_key(json.loads(text))
    if text.startswith("-----BEGIN "):
        loaded = serialization.load_pem_public_key(text.encode("utf-8"))
    else:
        der = base64.b64decode(text, validate=True)
        loaded = serialization.load_der_public_key(der)
    if not isinstance(
        loaded, (rsa.RSAPublicKey, x25519.X25519PublicKey, ec.EllipticCurvePublicKey)
    ):
        raise ValueError(f"Unsupported public key type: {type(loaded).__name__}")
    return loaded


def _decrypt_content(
    enc: str, cek: bytes, aad: bytes, iv: bytes, ciphertext: bytes, tag: bytes
) -> bytes:
    if enc in _GCM_SPECS:
        if len(cek) != _GCM_SPECS[enc].key_bytes or len(iv) != 12 or len(tag) != 16:
            raise JweDecryptionError("Invalid AES-GCM parameters")
        try:
            return AESGCM(cek).decrypt(iv, ciphertext + tag, aad)
        except InvalidTag as exc:
            raise JweDecryptionError("AES-GCM authentication failed") from exc

    if enc in _CBC_HMAC_SPECS:
        spec = _CBC_HMAC_SPECS[enc]
        if len(cek) != spec.key_bytes or len(iv) != 16:
            raise JweDecryptionError("Invalid AES-CBC-HMAC parameters")
        half = spec.key_bytes // 2
        mac_key, enc_key = cek[:half], cek[half:]
        al = struct.pack(">Q", len(aad) * 8)
        digest = std_hmac.new(
            mac_key, aad + iv + ciphertext + al, spec.hash_name
        ).digest()
        if not std_hmac.compare_digest(digest[:half], tag):
            raise JweDecryptionError("AES-CBC-HMAC authentication failed")
        decryptor = Cipher(algorithms.AES(enc_key), modes.CBC(iv)).decryptor()
        padded = decryptor.update(ciphertext) + decryptor.finalize()
        unpadder = sym_padding.PKCS7(128).unpadder()
        try:
            return unpadder.update(padded) + unpadder.finalize()
        except ValueError as exc:
            raise JweDecryptionError("Invalid PKCS7 padding") from exc

    raise JweDecryptionError(f"Unsupported JWE enc: {enc!r}")


def _encrypt_content(
    enc: str, cek: bytes, aad: bytes, iv: bytes, plaintext: bytes
) -> tuple[bytes, bytes]:
    if enc in _GCM_SPECS:
        if len(cek) != _GCM_SPECS[enc].key_bytes or len(iv) != 12:
            raise ValueError("Invalid AES-GCM encryption parameters")
        combined = AESGCM(cek).encrypt(iv, plaintext, aad)
        return combined[:-16], combined[-16:]

    if enc in _CBC_HMAC_SPECS:
        spec = _CBC_HMAC_SPECS[enc]
        if len(cek) != spec.key_bytes or len(iv) != 16:
            raise ValueError("Invalid AES-CBC-HMAC encryption parameters")
        half = spec.key_bytes // 2
        mac_key, enc_key = cek[:half], cek[half:]
        padder = sym_padding.PKCS7(128).padder()
        padded = padder.update(plaintext) + padder.finalize()
        encryptor = Cipher(algorithms.AES(enc_key), modes.CBC(iv)).encryptor()
        ciphertext = encryptor.update(padded) + encryptor.finalize()
        al = struct.pack(">Q", len(aad) * 8)
        digest = std_hmac.new(
            mac_key, aad + iv + ciphertext + al, spec.hash_name
        ).digest()
        return ciphertext, digest[:half]

    raise ValueError(f"Unsupported JWE enc: {enc!r}")


def _ecdh_shared_secret(priv: PrivateJweKey, peer_pub: PublicJweKey) -> bytes:
    if isinstance(priv, x25519.X25519PrivateKey) and isinstance(
        peer_pub, x25519.X25519PublicKey
    ):
        return priv.exchange(peer_pub)
    if isinstance(priv, ec.EllipticCurvePrivateKey) and isinstance(
        peer_pub, ec.EllipticCurvePublicKey
    ):
        return priv.exchange(ec.ECDH(), peer_pub)
    raise JweDecryptionError("Key type mismatch for ECDH key agreement")


def _unwrap_cek(
    alg: str,
    enc: str,
    header: dict[str, Any],
    encrypted_key: bytes,
    priv_key: PrivateJweKey,
) -> bytes:
    if alg in ("RSA-OAEP-256", "RSA-OAEP"):
        if not isinstance(priv_key, rsa.RSAPrivateKey):
            raise JweDecryptionError("RSA key required for RSA-OAEP decryption")
        hash_alg = hashes.SHA256() if alg == "RSA-OAEP-256" else hashes.SHA1()
        pad = asym_padding.OAEP(
            mgf=asym_padding.MGF1(algorithm=hash_alg),
            algorithm=hash_alg,
            label=None,
        )
        try:
            return priv_key.decrypt(encrypted_key, pad)
        except ValueError as exc:
            raise JweDecryptionError("RSA key unwrap failed") from exc

    if alg == "ECDH-ES" or alg in _ECDH_KW_BITS:
        epk_raw = header.get("epk")
        if not isinstance(epk_raw, dict):
            raise JweFormatError("ECDH JWE header missing 'epk'")
        peer_pub = _jwk_to_public_key(epk_raw)
        secret = _ecdh_shared_secret(priv_key, peer_pub)
        if alg == "ECDH-ES":
            if encrypted_key:
                raise JweFormatError("ECDH-ES must have an empty encrypted_key")
            return _concat_kdf(secret, enc, _enc_key_bits(enc), header)
        kek = _concat_kdf(secret, alg, _ECDH_KW_BITS[alg], header)
        try:
            return aes_key_unwrap(kek, encrypted_key)
        except Exception as exc:
            raise JweDecryptionError(f"ECDH key unwrap failed: {exc}") from exc

    raise JweDecryptionError(f"Unsupported JWE alg: {alg!r}")


def encrypt_jwe(
    plaintext: bytes | str,
    public_key: PublicJweKey,
    *,
    kid: str | None = None,
    alg: str | None = None,
    enc: str = "A256GCM",
) -> str:
    """Encrypt bytes/string into RFC 7516 JWE compact serialization."""
    data = plaintext.encode("utf-8") if isinstance(plaintext, str) else plaintext
    header: dict[str, Any] = {"enc": enc}
    if kid:
        header["kid"] = kid

    cek_bits = _enc_key_bits(enc)
    cek_len = cek_bits // 8

    if isinstance(public_key, rsa.RSAPublicKey):
        chosen_alg = alg or "RSA-OAEP-256"
        if chosen_alg not in ("RSA-OAEP-256", "RSA-OAEP"):
            raise ValueError(f"Unsupported RSA JWE alg: {chosen_alg!r}")
        header["alg"] = chosen_alg
        cek = os.urandom(cek_len)
        hash_alg = hashes.SHA256() if chosen_alg == "RSA-OAEP-256" else hashes.SHA1()
        pad = asym_padding.OAEP(
            mgf=asym_padding.MGF1(algorithm=hash_alg),
            algorithm=hash_alg,
            label=None,
        )
        encrypted_key = public_key.encrypt(cek, pad)
    elif isinstance(public_key, (x25519.X25519PublicKey, ec.EllipticCurvePublicKey)):
        chosen_alg = alg or "ECDH-ES+A256KW"
        if isinstance(public_key, x25519.X25519PublicKey):
            eph_priv: PrivateJweKey = x25519.X25519PrivateKey.generate()
        else:
            eph_priv = ec.generate_private_key(public_key.curve)
        header["alg"] = chosen_alg
        header["epk"] = _public_key_to_jwk(eph_priv.public_key())
        secret = _ecdh_shared_secret(eph_priv, public_key)
        if chosen_alg == "ECDH-ES":
            cek = _concat_kdf(secret, enc, cek_bits, header)
            encrypted_key = b""
        elif chosen_alg in _ECDH_KW_BITS:
            cek = os.urandom(cek_len)
            kek = _concat_kdf(secret, chosen_alg, _ECDH_KW_BITS[chosen_alg], header)
            encrypted_key = aes_key_wrap(kek, cek)
        else:
            raise ValueError(f"Unsupported ECDH JWE alg: {chosen_alg!r}")
    else:
        raise ValueError(f"Unsupported public key type: {type(public_key).__name__}")

    protected_b64 = _b64u_encode(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    iv = os.urandom(12 if enc in _GCM_SPECS else 16)
    ciphertext, tag = _encrypt_content(
        enc, cek, protected_b64.encode("ascii"), iv, data
    )
    return ".".join(
        (
            protected_b64,
            _b64u_encode(encrypted_key),
            _b64u_encode(iv),
            _b64u_encode(ciphertext),
            _b64u_encode(tag),
        )
    )


class _ParsedJwe(NamedTuple):
    protected_b64: str
    protected_header: dict[str, Any]
    encrypted_key: bytes
    iv: bytes
    ciphertext: bytes
    tag: bytes
    aad_extra: str | None


def parse_jwe_parts(raw_payload: str) -> tuple[list[_ParsedJwe], str | None]:
    """Parse compact JWE or JSON JWE envelope.

    Returns candidate (_ParsedJwe items, envelope kid if known).
    Raises JweFormatError when payload is not valid JWE.
    """
    text = raw_payload.strip()
    if not text:
        raise JweFormatError("empty payload")

    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise JweFormatError(f"invalid JSON JWE wrapper: {exc}") from exc
        if not isinstance(obj, dict):
            raise JweFormatError("JWE JSON payload must be an object")

        for wrapper_key in ("jwe", "token", "ciphertext_jwe"):
            if wrapper_key in obj:
                inner = obj[wrapper_key]
                if not isinstance(inner, str):
                    raise JweFormatError(f"wrapper field {wrapper_key!r} must be str")
                return parse_jwe_parts(inner)

        protected_b64 = obj.get("protected")
        iv_b64 = obj.get("iv")
        ct_b64 = obj.get("ciphertext")
        tag_b64 = obj.get("tag")
        if not all(
            isinstance(v, str) for v in (protected_b64, iv_b64, ct_b64, tag_b64)
        ):
            raise JweFormatError("JSON object is not a JWE serialization")

        assert isinstance(protected_b64, str)
        assert isinstance(iv_b64, str)
        assert isinstance(ct_b64, str)
        assert isinstance(tag_b64, str)
        header = _decode_protected_header(protected_b64)
        aad_extra = obj.get("aad") if isinstance(obj.get("aad"), str) else None
        iv = _b64u_decode(iv_b64)
        ct = _b64u_decode(ct_b64)
        tag = _b64u_decode(tag_b64)

        recipients = obj.get("recipients")
        if isinstance(recipients, list) and recipients:
            parsed: list[_ParsedJwe] = []
            for rec in recipients:
                if not isinstance(rec, dict):
                    continue
                merged_hdr = dict(header)
                if isinstance(rec.get("header"), dict):
                    merged_hdr.update(rec["header"])
                ek_str = rec.get("encrypted_key", "")
                if not isinstance(ek_str, str):
                    continue
                parsed.append(
                    _ParsedJwe(
                        protected_b64,
                        merged_hdr,
                        _b64u_decode(ek_str),
                        iv,
                        ct,
                        tag,
                        aad_extra,
                    )
                )
            if not parsed:
                raise JweFormatError("JWE recipients list contained no valid entries")
            return parsed, parsed[0].protected_header.get("kid")

        ek_b64 = obj.get("encrypted_key", "")
        if not isinstance(ek_b64, str):
            raise JweFormatError("encrypted_key must be string")
        item = _ParsedJwe(
            protected_b64, header, _b64u_decode(ek_b64), iv, ct, tag, aad_extra
        )
        return [item], header.get("kid")

    parts = text.split(".")
    if len(parts) != 5:
        raise JweFormatError("compact JWE must have 5 dot-separated segments")
    protected_b64, ek_b64, iv_b64, ct_b64, tag_b64 = parts
    header = _decode_protected_header(protected_b64)
    item = _ParsedJwe(
        protected_b64,
        header,
        _b64u_decode(ek_b64),
        _b64u_decode(iv_b64),
        _b64u_decode(ct_b64),
        _b64u_decode(tag_b64),
        None,
    )
    return [item], header.get("kid")


def _decode_protected_header(protected_b64: str) -> dict[str, Any]:
    try:
        header = json.loads(_b64u_decode(protected_b64).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JweFormatError(f"invalid JWE protected header: {exc}") from exc
    if not isinstance(header, dict) or "alg" not in header or "enc" not in header:
        raise JweFormatError("JWE protected header must include 'alg' and 'enc'")
    return header


def decrypt_jwe_with_candidates(
    parsed_items: list[_ParsedJwe],
    keys: list[tuple[str | None, PrivateJweKey]],
) -> bytes:
    """Attempt JWE decryption against candidate private keys."""
    if not keys:
        raise JweKeyUnavailableError("No private decryption keys loaded")

    last_error: Exception | None = None
    for item in parsed_items:
        alg = item.protected_header.get("alg")
        enc = item.protected_header.get("enc")
        kid = item.protected_header.get("kid")
        if not isinstance(alg, str) or not isinstance(enc, str):
            raise JweFormatError("JWE header 'alg' and 'enc' must be strings")

        # Try matching kid first, then all remaining keys (handles pre-kid / overlap).
        if isinstance(kid, str) and kid:
            ordered = sorted(keys, key=lambda kv: 0 if kv[0] == kid else 1)
        else:
            ordered = keys

        aad_str = (
            f"{item.protected_b64}.{item.aad_extra}"
            if item.aad_extra
            else item.protected_b64
        )
        aad = aad_str.encode("ascii")

        for _, priv in ordered:
            try:
                cek = _unwrap_cek(
                    alg, enc, item.protected_header, item.encrypted_key, priv
                )
                return _decrypt_content(
                    enc, cek, aad, item.iv, item.ciphertext, item.tag
                )
            except (JweDecryptionError, JweFormatError) as exc:
                last_error = exc
                continue

    if isinstance(last_error, JweDecryptionError):
        raise last_error
    raise JweDecryptionError(str(last_error) if last_error else "JWE decryption failed")


class _ParsedKeyEntry(NamedTuple):
    kid: str | None
    raw_id: bytes
    key: Any
    active_after: float


@dataclass
class _KeyRecord:
    stamp: tuple[tuple[int, int] | None, tuple[int, int] | None] | None = None
    checked_at: float = 0.0
    current: list[_ParsedKeyEntry] = field(default_factory=list)
    previous: list[_ParsedKeyEntry] = field(default_factory=list)
    retired: list[tuple[float, _ParsedKeyEntry]] = field(default_factory=list)


class VaultJweKeyRing:
    """Reads directional Guardian JWE keypairs from Vault Agent's shared volume.

    - Private keys (`comm/guardian/<peer>/private.{json,pem}` + optional
      `private.prev.json`): decrypt inbound JWEs across rotation windows and
      TaskManager restarts.
    - Public keys (`comm/<peer>/guardian/public.{json,pem}` + optional
      `public.prev.json`): encrypt outbound JWEs while respecting ``active_after``
      sender-side overlap timestamps.
    """

    def __init__(
        self,
        secrets_dir: str | Path,
        *,
        owner: str = "guardian",
        poll_interval_s: float = 2.0,
        min_refresh_s: float = 1.0,
        rotation_grace_s: float = 3600.0,
    ):
        self._root = Path(secrets_dir)
        self._owner = owner.strip().lower()
        self._poll_interval = poll_interval_s
        self._min_refresh = min_refresh_s
        self._rotation_grace = rotation_grace_s
        self._lock = threading.RLock()
        self._private_records: dict[str, _KeyRecord] = {}
        self._public_records: dict[str, _KeyRecord] = {}

    @staticmethod
    def _parse_active_after(value: Any) -> float:
        if isinstance(value, bool) or value is None:
            return 0.0
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                return 0.0
        return 0.0

    @classmethod
    def _parse_secret_file(
        cls, path: Path, *, is_private: bool
    ) -> list[_ParsedKeyEntry]:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []

        kid: str | None = None
        active_after = 0.0
        candidates: list[str] = []
        if path.suffix.lower() == ".json" or text.startswith("{"):
            raw_obj = json.loads(text)
            if not isinstance(raw_obj, dict):
                return []
            inner = (
                raw_obj["data"] if isinstance(raw_obj.get("data"), dict) else raw_obj
            )
            kid_val = inner.get("kid")
            if isinstance(kid_val, str) and kid_val:
                kid = kid_val
            active_after = cls._parse_active_after(inner.get("active_after"))
            fingerprint = inner.get("fingerprint")
            field_names = (
                ("private_key", "key", "pem")
                if is_private
                else ("public_key", "key", "pem")
            )
            for fname in field_names:
                val = inner.get(fname)
                if isinstance(val, str) and val.strip():
                    if not is_private and isinstance(fingerprint, str) and fingerprint:
                        digest = hashlib.sha256(val.encode()).hexdigest()
                        if digest != fingerprint:
                            raise ValueError("public key failed integrity check")
                    candidates.append(val)
        else:
            candidates.append(text)

        parsed: list[_ParsedKeyEntry] = []
        for candidate in candidates:
            key = (
                load_jwe_private_key(candidate)
                if is_private
                else load_jwe_public_key(candidate)
            )
            raw_id = candidate.strip().encode("utf-8")
            parsed.append(_ParsedKeyEntry(kid, raw_id, key, active_after))
        return parsed

    def _resolve_paths(self, peer: str, *, is_private: bool) -> list[Path]:
        if is_private:
            base = self._root / "comm" / self._owner / peer
            return [base / "private.json", base / "private.pem"]
        base = self._root / "comm" / peer / self._owner
        return [base / "public.json", base / "public.pem"]

    def _resolve_prev_path(self, peer: str, *, is_private: bool) -> Path:
        if is_private:
            return self._root / "comm" / self._owner / peer / "private.prev.json"
        return self._root / "comm" / peer / self._owner / "public.prev.json"

    @staticmethod
    def _stat_stamp(path: Path) -> tuple[int, int] | None:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _load_peer_record(
        self, peer: str, *, is_private: bool, refresh: bool
    ) -> list[_ParsedKeyEntry]:
        now = time.monotonic()
        records = self._private_records if is_private else self._public_records
        with self._lock:
            record = records.setdefault(peer, _KeyRecord())
            age = now - record.checked_at
            min_wait = self._min_refresh if refresh else self._poll_interval
            if record.stamp is not None and age < min_wait:
                return self._active_entries(record, now)

            record.checked_at = now
            prev_path = self._resolve_prev_path(peer, is_private=is_private)
            prev_stamp = self._stat_stamp(prev_path)

            primary_path: Path | None = None
            primary_stamp: tuple[int, int] | None = None
            for candidate_path in self._resolve_paths(peer, is_private=is_private):
                st_stamp = self._stat_stamp(candidate_path)
                if st_stamp is not None:
                    primary_path = candidate_path
                    primary_stamp = st_stamp
                    break

            combined_stamp = (primary_stamp, prev_stamp)
            if record.stamp is not None and combined_stamp == record.stamp:
                return self._active_entries(record, now)

            loaded_primary: list[_ParsedKeyEntry] = []
            if primary_path is not None:
                try:
                    loaded_primary = self._parse_secret_file(
                        primary_path, is_private=is_private
                    )
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    logger.warning(
                        "Failed to load Vault JWE key %s: %s", primary_path, exc
                    )

            loaded_prev: list[_ParsedKeyEntry] = []
            if prev_stamp is not None:
                try:
                    loaded_prev = self._parse_secret_file(
                        prev_path, is_private=is_private
                    )
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    logger.warning(
                        "Failed to load previous Vault JWE key %s: %s", prev_path, exc
                    )

            if loaded_primary:
                if record.current:
                    new_ids = {entry.raw_id for entry in loaded_primary}
                    for prev_entry in record.current:
                        if prev_entry.raw_id not in new_ids:
                            record.retired.append((now, prev_entry))
                record.current = loaded_primary
                record.previous = loaded_prev
                record.stamp = combined_stamp
            elif loaded_prev:
                record.previous = loaded_prev
                record.stamp = combined_stamp

            return self._active_entries(record, now)

    def _active_entries(self, record: _KeyRecord, now: float) -> list[_ParsedKeyEntry]:
        record.retired = [
            (ts, entry)
            for ts, entry in record.retired
            if now - ts <= self._rotation_grace
        ]
        seen = {entry.raw_id for entry in record.current}
        result: list[_ParsedKeyEntry] = list(record.current)
        for entry in record.previous:
            if entry.raw_id not in seen:
                seen.add(entry.raw_id)
                result.append(entry)
        for _, entry in reversed(record.retired):
            if entry.raw_id not in seen:
                seen.add(entry.raw_id)
                result.append(entry)
        return result

    def _load_peer_keys(
        self, peer: str, *, is_private: bool, refresh: bool
    ) -> list[tuple[str | None, Any]]:
        entries = self._load_peer_record(peer, is_private=is_private, refresh=refresh)
        return [(entry.kid, entry.key) for entry in entries]

    @staticmethod
    def _select_public_entry(
        entries: list[_ParsedKeyEntry], *, now_wall: float | None = None
    ) -> _ParsedKeyEntry:
        """Select active public key respecting ``active_after`` overlap window."""
        current_time = time.time() if now_wall is None else now_wall
        latest = entries[0]
        if latest.active_after <= current_time or len(entries) == 1:
            return latest
        for candidate in entries[1:]:
            if candidate.active_after <= current_time:
                return candidate
        return entries[1]

    def decrypt_from_peer(self, raw_payload: str, peer: str = "twin") -> str:
        """Verify JWE encryption from `peer` and decrypt using Guardian private key."""
        parsed_items, _ = parse_jwe_parts(raw_payload)
        keys = self._load_peer_keys(peer, is_private=True, refresh=False)
        try:
            plaintext = decrypt_jwe_with_candidates(parsed_items, keys)
        except (JweDecryptionError, JweKeyUnavailableError):
            refreshed = self._load_peer_keys(peer, is_private=True, refresh=True)
            if not refreshed:
                raise
            plaintext = decrypt_jwe_with_candidates(parsed_items, refreshed)

        try:
            return plaintext.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JweDecryptionError(
                "Decrypted JWE payload is not valid UTF-8"
            ) from exc

    def encrypt_for_peer(
        self,
        plaintext: bytes | str,
        peer: str = "brain",
        *,
        alg: str | None = None,
        enc: str = "A256GCM",
    ) -> str:
        """Encrypt payload into JWE using peer's public key from Vault."""
        entries = self._load_peer_record(peer, is_private=False, refresh=False)
        if not entries:
            entries = self._load_peer_record(peer, is_private=False, refresh=True)
        if not entries:
            raise JweKeyUnavailableError(
                f"No public encryption key available for peer {peer!r}"
            )
        selected = self._select_public_entry(entries)
        return encrypt_jwe(plaintext, selected.key, kid=selected.kid, alg=alg, enc=enc)
