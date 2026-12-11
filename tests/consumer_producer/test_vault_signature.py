"""Tests for Vault Agent sidecar key loading, rotation, and Flink verification."""

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation import (
    REJECTED,
    CompositeKeyProvider,
    DeviceKeyProvider,
    Ed25519SignatureVerifier,
    VaultFileKeyProvider,
    VerifySignature,
)


def _pub_pem(priv: Ed25519PrivateKey) -> str:
    return (
        priv.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )


def _priv_pem(priv: Ed25519PrivateKey) -> str:
    return priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("utf-8")


def _pub_b64_raw(priv: Ed25519PrivateKey) -> str:
    raw = priv.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    return base64.b64encode(raw).decode("ascii")


def _sign(priv: Ed25519PrivateKey, payload: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    sig = base64.b64encode(priv.sign(body)).decode("ascii")
    return {**payload, "sig": sig}


class _FakeMcpClient:
    def __init__(self, keys: dict[str, str]):
        self._keys = keys
        self.calls: list[str] = []

    def get_device_key(self, device_id: str) -> str | None:
        self.calls.append(device_id)
        return self._keys.get(device_id)


def test_vault_provider_loads_pem_and_channel_json(tmp_path: Path):
    priv = Ed25519PrivateKey.generate()
    pub_pem = _pub_pem(priv)
    channel_dir = tmp_path / "comm" / "twin" / "guardian"
    channel_dir.mkdir(parents=True)
    secret_path = channel_dir / "public.json"
    secret_path.write_text(
        json.dumps(
            {
                "data": {
                    "public_key": pub_pem,
                    "kid": "twin-guardian-1",
                    "fingerprint": hashlib.sha256(pub_pem.encode()).hexdigest(),
                },
                "metadata": {"version": 1},
            }
        ),
        encoding="utf-8",
    )

    provider = VaultFileKeyProvider(
        tmp_path, poll_interval_s=0.0, allow_channel_key=True
    )
    verifier = Ed25519SignatureVerifier(provider)

    msg = _sign(priv, {"device_id": "z1-wl1", "value": 3.2})
    assert verifier.has_key(msg)
    assert verifier.verify(msg)

    tampered = {**msg, "value": 9.9}
    assert not verifier.verify(tampered)


def test_vault_provider_handles_rotation_overlap(tmp_path: Path):
    old_priv = Ed25519PrivateKey.generate()
    new_priv = Ed25519PrivateKey.generate()

    devices_dir = tmp_path / "devices"
    devices_dir.mkdir(parents=True)
    key_file = devices_dir / "z1-wl1.pem"
    key_file.write_text(_pub_pem(old_priv), encoding="utf-8")

    provider = VaultFileKeyProvider(
        tmp_path, poll_interval_s=0.0, min_refresh_s=0.0, rotation_grace_s=3600.0
    )
    verifier = Ed25519SignatureVerifier(provider)

    old_msg = _sign(old_priv, {"device_id": "z1-wl1", "seq": 1})
    assert verifier.verify(old_msg)

    # Rotate key on disk with explicit mtime advance (PEM lengths match).
    prev_st = key_file.stat()
    key_file.write_text(_pub_pem(new_priv), encoding="utf-8")
    os.utime(key_file, ns=(prev_st.st_atime_ns, prev_st.st_mtime_ns + 1_000_000_000))

    new_msg = _sign(new_priv, {"device_id": "z1-wl1", "seq": 2})
    assert verifier.verify(new_msg)
    # In-flight message signed by previous key remains valid during grace window.
    assert verifier.verify(old_msg)


def test_vault_provider_rejects_tampered_fingerprint_and_traversal(tmp_path: Path):
    priv = Ed25519PrivateKey.generate()
    devices_dir = tmp_path / "devices"
    devices_dir.mkdir(parents=True)
    (devices_dir / "z1-wl1.json").write_text(
        json.dumps(
            {
                "public_key": _pub_pem(priv),
                "fingerprint": "0" * 64,
            }
        ),
        encoding="utf-8",
    )

    provider = VaultFileKeyProvider(tmp_path, allow_channel_key=False)
    assert provider.get("z1-wl1") is None
    assert provider.get("../../etc/passwd") is None


def test_composite_key_provider_prefers_vault_and_falls_back_to_mcp(tmp_path: Path):
    vault_priv = Ed25519PrivateKey.generate()
    mcp_priv = Ed25519PrivateKey.generate()

    devices_dir = tmp_path / "devices"
    devices_dir.mkdir(parents=True)
    (devices_dir / "keys.json").write_text(
        json.dumps({"z1-wl1": _pub_b64_raw(vault_priv)}),
        encoding="utf-8",
    )

    fake_mcp: Any = _FakeMcpClient({"z2-wl1": _pub_b64_raw(mcp_priv)})
    provider = CompositeKeyProvider(
        primary=VaultFileKeyProvider(tmp_path, allow_channel_key=False),
        fallback=DeviceKeyProvider(fake_mcp),
    )
    verifier = Ed25519SignatureVerifier(provider)

    assert verifier.verify(_sign(vault_priv, {"device_id": "z1-wl1", "value": 1.0}))
    assert fake_mcp.calls == []

    assert verifier.verify(_sign(mcp_priv, {"device_id": "z2-wl1", "value": 2.0}))
    assert fake_mcp.calls == ["z2-wl1"]


def test_verify_signature_process_function_in_vault_mode(tmp_path: Path):
    priv = Ed25519PrivateKey.generate()
    devices_dir = tmp_path / "devices"
    devices_dir.mkdir(parents=True)
    (devices_dir / "z1-wl1.pem").write_text(_pub_pem(priv), encoding="utf-8")

    op = VerifySignature(
        skip_verification=False,
        vault_secrets_dir=str(tmp_path),
        key_source="vault",
    )
    ctx: Any = None
    op.open(ctx)
    try:
        valid = _sign(priv, {"device_id": "z1-wl1", "value": 4.5})
        out_valid = list(op.process_element(json.dumps(valid), ctx))
        assert len(out_valid) == 1
        assert isinstance(out_valid[0], str)
        parsed = json.loads(out_valid[0])
        assert "sig" not in parsed
        assert parsed["value"] == 4.5

        bad_sig = {**valid, "value": 99.0}
        out_bad = list(op.process_element(json.dumps(bad_sig), ctx))
        assert len(out_bad) == 1
        assert isinstance(out_bad[0], tuple)
        tag, err_json = out_bad[0]
        assert tag == REJECTED
        assert json.loads(err_json)["error_code"] == "E200_BAD_SIGNATURE"

        unknown = _sign(priv, {"device_id": "rogue-99", "value": 1.0})
        out_unknown = list(op.process_element(json.dumps(unknown), ctx))
        assert len(out_unknown) == 1
        assert isinstance(out_unknown[0], tuple)
        tag, err_json = out_unknown[0]
        assert tag == REJECTED
        assert json.loads(err_json)["error_code"] == "E201_UNKNOWN_DEVICE"
    finally:
        op.close()


def _verify_confirmation(pub_src: Ed25519PrivateKey, msg: dict[str, Any]) -> None:
    keys = (
        "device_id",
        "expires_at",
        "issued_at",
        "reading_id",
        "reasons",
        "state",
        "trust",
        "verdict_id",
    )
    canonical = json.dumps({k: msg[k] for k in keys}, sort_keys=True).encode("utf-8")
    pub_src.public_key().verify(base64.b64decode(msg["sig"]), canonical)


def test_verify_signature_rejects_x25519_channel_key_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    x_priv = x25519.X25519PrivateKey.generate()
    x_pub_pem = (
        x_priv.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    channel_dir = tmp_path / "comm" / "twin" / "guardian"
    channel_dir.mkdir(parents=True)
    (channel_dir / "public.json").write_text(
        json.dumps(
            {
                "data": {
                    "public_key": x_pub_pem,
                    "kid": "twin-guardian-x25519",
                    "fingerprint": hashlib.sha256(x_pub_pem.encode()).hexdigest(),
                }
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("VAULT_ALLOW_CHANNEL_KEY", "true")
    op = VerifySignature(
        skip_verification=False,
        vault_secrets_dir=str(tmp_path),
        key_source="vault",
    )
    with pytest.raises(ValueError, match="Ed25519"):
        op.open(None)  # type: ignore[arg-type]


def test_mock_twin_deterministic_ed25519_signing_verifies_via_mcp_provider():
    import sys
    from datetime import UTC, datetime

    twin_dir = str(Path(__file__).resolve().parents[2] / "mocks" / "twin")
    if twin_dir not in sys.path:
        sys.path.insert(0, twin_dir)
    from city_simulation import MockCitySimulator  # type: ignore[import-not-found]
    from twin_service import _sensor_to_twin_payload  # type: ignore[import-not-found]

    from guardian_layer.utils.schema import Metadata, Sensor

    # Two independent simulator instances with the same seed (producer vs MCP server)
    producer_sim = MockCitySimulator(seed=42)
    mcp_sim = MockCitySimulator(seed=42)

    reading = Sensor(
        reading_id="r-test-z1-wl1-1",
        sensor_id="z1-wl1",
        cluster_id="water_level",
        timestamp=datetime(2026, 12, 11, 10, 0, tzinfo=UTC),
        value=3.2,
        unit="m",
        status="ok",
        metadata=Metadata(
            lat=36.8,
            lon=10.18,
            packet_order=1,
            type="water_level",
            lower_range=0.0,
            upper_range=12.0,
            zone_id="zone-1",
        ),
    )
    signed_json = _sensor_to_twin_payload(reading, 1, signer=producer_sim.sign_payload)
    signed_payload = json.loads(signed_json)
    assert "sig" in signed_payload

    mcp_pub = mcp_sim.get_device_public_key("z1-wl1")
    assert mcp_pub is not None
    fake_mcp = _FakeMcpClient({"z1-wl1": mcp_pub})
    verifier = Ed25519SignatureVerifier(DeviceKeyProvider(fake_mcp))  # type: ignore[arg-type]

    assert verifier.has_key(signed_payload)
    assert verifier.verify(signed_payload)
    assert not verifier.verify({**signed_payload, "value": 99.9})


def test_verify_signature_defaults_to_mcp_key_source(
    monkeypatch: pytest.MonkeyPatch,
):
    from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation.operators import (  # noqa: E501
        signature as sig_mod,
    )

    priv = Ed25519PrivateKey.generate()
    fake_mcp = _FakeMcpClient({"z1-wl1": _pub_b64_raw(priv)})
    captured_urls: list[str | None] = []

    def _fake_factory(url: str | None = None, *, timeout_s: float = 15.0):
        captured_urls.append(url)
        return fake_mcp

    monkeypatch.delenv("KEY_SOURCE", raising=False)
    monkeypatch.setenv("VAULT_SECRETS_DIR", "/vault/secrets")
    monkeypatch.setattr(sig_mod, "mcp_client_from_env", _fake_factory)

    op = VerifySignature(
        skip_verification=False, mcp_url="https://mock-twin-mcp:8740/mcp"
    )
    op.open(None)  # type: ignore[arg-type]
    assert captured_urls == ["https://mock-twin-mcp:8740/mcp"]
    signed = _sign(priv, {"device_id": "z1-wl1", "value": 3.2})
    out = list(op.process_element(json.dumps(signed), None))  # type: ignore[arg-type]
    assert len(out) == 1
    assert isinstance(out[0], str)
    assert "sig" not in json.loads(out[0])


def test_mcp_client_get_device_key_unwraps_fastmcp_result():
    from types import SimpleNamespace

    from guardian_layer.mcp_client.client import McpToolClient

    client = object.__new__(McpToolClient)
    client.call_tool = lambda name, args: SimpleNamespace(result="  abc123==  ")  # type: ignore[method-assign]
    assert client.get_device_key("z1-wl1") == "abc123=="

    client.call_tool = lambda name, args: SimpleNamespace(result=None)  # type: ignore[method-assign]
    assert client.get_device_key("rogue-1") is None
