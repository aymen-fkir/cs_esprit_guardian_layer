import base64
import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastmcp import Client
from mcp.server.mcpserver import MCPServer

from guardian_layer.consumer.reading_crypto import ReadingCrypto
from guardian_layer.consumer.validator import Validator

pytestmark = pytest.mark.asyncio

LOGGER = "guardian_layer.consumer"
SIGNER = Ed25519PrivateKey.generate()
READING = {"device_id": "pump-07", "value": 4.2, "seq": 42}
DEVICE = {
    "device_id": "pump-07",
    "zone_id": "zone-1",
    "device_type": "pressure",
    "unit": "bar",
    "lat": 36.8,
    "lon": 10.18,
    "min_val": 0.0,
    "max_val": 10.0,
    "status": "ok",
    "actuator_state": None,
}
METADATA = {
    "device_type": "pressure",
    "unit": "bar",
    "lat": 36.8,
    "lon": 10.18,
    "min_val": 0.0,
    "max_val": 10.0,
}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def public_b64(signer, encoding=Encoding.Raw, fmt=PublicFormat.Raw) -> str:
    return b64(signer.public_key().public_bytes(encoding, fmt))


@pytest.fixture
def twin():
    """An in-memory MCP server with the twin's two tools; tests change its answers."""
    state = SimpleNamespace(
        keys={"pump-07": public_b64(SIGNER)},
        devices=[DEVICE],
        key_error=False,
        list_error=False,
        key_calls=[],
        list_calls=[],
    )
    server = MCPServer("twin")  # the class the twin itself uses

    @server.tool()
    def get_device_key(device_id: str) -> str | None:
        state.key_calls.append(device_id)
        if state.key_error:
            raise RuntimeError("twin failure")
        return state.keys.get(device_id)

    @server.tool()
    def list_devices(zone_id: str | None = None) -> list[dict[str, Any]]:
        state.list_calls.append(zone_id)
        if state.list_error:
            raise RuntimeError("twin failure")
        return state.devices

    state.server = server
    return state


@pytest.fixture(scope="module")
def rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest_asyncio.fixture
async def client(twin):
    async with Client(twin.server) as connected:
        yield connected


@pytest_asyncio.fixture
async def validator(client, rsa_key):
    validator = Validator(client, rsa_key, zone_id="zone-1")
    await validator.refresh_metadata()
    return validator


@pytest.fixture
def validator_log(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    return caplog


def encrypt(rsa_key, data: bytes) -> bytes:
    return rsa_key.public_key().encrypt(
        data,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )


def sign(reading, signer=SIGNER):
    return {**reading, "sig": b64(signer.sign(ReadingCrypto.signed_bytes(reading)))}


def message(rsa_key, reading) -> bytes:
    return encrypt(rsa_key, json.dumps(reading).encode())


def warnings_of(log) -> list[str]:
    return [r.getMessage() for r in log.records if r.levelno == logging.WARNING]


# decryption


async def test_undecryptable_message_is_dropped(validator):
    assert await validator.process(b"not ciphertext") is None


async def test_wrong_rsa_key_is_dropped(validator):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert await validator.process(message(other, sign(READING))) is None


async def test_non_object_json_is_dropped(validator, rsa_key):
    assert await validator.process(encrypt(rsa_key, b"[1, 2]")) is None


# signature


async def test_valid_signature_is_enriched_and_forwarded(validator, rsa_key):
    signed = sign(READING)
    assert await validator.process(message(rsa_key, signed)) == {
        **signed,
        "metadata": METADATA,
    }


async def test_der_encoded_key_is_accepted(validator, twin, rsa_key):
    twin.keys["pump-07"] = public_b64(
        SIGNER, Encoding.DER, PublicFormat.SubjectPublicKeyInfo
    )
    assert await validator.process(message(rsa_key, sign(READING))) is not None


async def test_tampered_payload_is_dropped(validator, rsa_key):
    tampered = {**sign(READING), "value": 99.0}
    assert await validator.process(message(rsa_key, tampered)) is None


async def test_wrong_signing_key_is_dropped(validator, rsa_key):
    forged = sign(READING, Ed25519PrivateKey.generate())
    assert await validator.process(message(rsa_key, forged)) is None


async def test_missing_signature_is_dropped(validator, rsa_key):
    assert await validator.process(message(rsa_key, READING)) is None


@pytest.mark.parametrize("sig", ["not base64!", b64(b"short"), 123, None])
async def test_malformed_signature_is_dropped(validator, rsa_key, sig):
    assert await validator.process(message(rsa_key, {**READING, "sig": sig})) is None


async def test_missing_device_id_is_dropped(validator, rsa_key):
    unsigned = sign({"value": 4.2, "seq": 42})
    assert await validator.process(message(rsa_key, unsigned)) is None


# key lookup


@pytest.mark.parametrize(
    "change",
    [
        {"key_error": True},  # the tool raises
        {"keys": {}},  # twin returns None
        {"keys": {"pump-07": "%%%"}},  # not base64
        {"keys": {"pump-07": b64(b"x" * 10)}},  # not a key
    ],
)
async def test_key_lookup_failure_is_dropped(validator, twin, rsa_key, change):
    for name, value in change.items():
        setattr(twin, name, value)
    assert await validator.process(message(rsa_key, sign(READING))) is None


async def test_key_is_requested_once_per_device(validator, twin, rsa_key):
    for _ in range(3):
        assert await validator.process(message(rsa_key, sign(READING))) is not None
    assert twin.key_calls == ["pump-07"]


async def test_failed_lookup_is_not_cached(validator, twin, rsa_key):
    twin.key_error = True
    assert await validator.process(message(rsa_key, sign(READING))) is None
    twin.key_error = False
    assert await validator.process(message(rsa_key, sign(READING))) is not None


# metadata


async def test_list_devices_is_called_with_zone_and_rekeyed(validator, twin):
    assert twin.list_calls == ["zone-1"]
    assert validator._metadata == {"pump-07": METADATA}


async def test_unknown_device_is_dropped_and_logged(
    validator, twin, rsa_key, validator_log
):
    other = Ed25519PrivateKey.generate()
    twin.keys["valve-02"] = public_b64(other)
    reading = sign({**READING, "device_id": "valve-02"}, other)
    assert await validator.process(message(rsa_key, reading)) is None
    assert any("valve-02 unknown device" in line for line in warnings_of(validator_log))


async def test_refresh_replaces_the_cache(validator, twin, rsa_key):
    twin.devices = [{**DEVICE, "max_val": 20.0}]
    assert await validator.refresh_metadata() is True
    result = await validator.process(message(rsa_key, sign(READING)))
    assert result is not None
    assert result["metadata"]["max_val"] == 20.0


async def test_refresh_drops_removed_devices(validator, twin, rsa_key):
    twin.devices = [{**DEVICE, "device_id": "valve-02"}]
    assert await validator.refresh_metadata() is True
    assert await validator.process(message(rsa_key, sign(READING))) is None


async def test_service_failure_keeps_the_old_cache(validator, twin, rsa_key):
    twin.list_error = True
    assert await validator.refresh_metadata() is False
    assert await validator.process(message(rsa_key, sign(READING))) is not None


async def test_service_down_at_start_fails_closed(client, twin, rsa_key):
    twin.list_error = True
    validator = Validator(client, rsa_key, zone_id="zone-1")
    assert await validator.refresh_metadata() is False
    assert await validator.process(message(rsa_key, sign(READING))) is None


@pytest.mark.parametrize("devices", ["oops", [{"device_id": 5}], [{}]])
async def test_malformed_answer_keeps_the_old_cache(validator, twin, rsa_key, devices):
    twin.devices = devices
    assert await validator.refresh_metadata() is False
    assert await validator.process(message(rsa_key, sign(READING))) is not None


async def test_malformed_entry_is_skipped(client, twin, rsa_key):
    twin.devices = [DEVICE, {"device_id": "broken"}]
    validator = Validator(client, rsa_key, zone_id="zone-1")
    assert await validator.refresh_metadata() is True
    assert validator._metadata == {"pump-07": METADATA}


async def test_injected_metadata_is_a_copy(validator, rsa_key):
    first = await validator.process(message(rsa_key, sign(READING)))
    assert first is not None
    first["metadata"]["unit"] = "psi"
    second = await validator.process(message(rsa_key, sign(READING)))
    assert second is not None
    assert second["metadata"]["unit"] == "bar"


# logging


async def test_mismatch_is_logged_without_secrets(validator, rsa_key, validator_log):
    tampered = {**sign(READING), "value": 99.0}
    assert await validator.process(message(rsa_key, tampered)) is None
    warnings = warnings_of(validator_log)
    assert any("invalid signature" in line for line in warnings)
    for line in warnings:
        assert tampered["sig"] not in line
        assert public_b64(SIGNER) not in line
