import base64
import json
import logging
from collections.abc import Mapping
from typing import Any

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from guardian_layer.consumer.reading_crypto import ReadingCrypto
from guardian_layer.consumer.validator import Validator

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


class FakeClient:
    def __init__(self, keys=None, error=None, devices=None, list_error=None) -> None:
        self.keys = {"pump-07": public_b64(SIGNER)} if keys is None else keys
        self.error = error
        self.devices: list[Mapping[str, Any]] = [DEVICE] if devices is None else devices
        self.list_error = list_error
        self.key_calls: list[str] = []
        self.list_calls: list[str | None] = []

    def get_device_key(self, device_id):
        self.key_calls.append(device_id)
        if self.error:
            raise self.error
        return self.keys.get(device_id)

    def list_devices(self, zone_id: str | None = None) -> list[Mapping[str, Any]]:
        self.list_calls.append(zone_id)
        if self.list_error:
            raise self.list_error
        return self.devices


@pytest.fixture(scope="module")
def rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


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


def make_validator(rsa_key, client=None) -> Validator:
    validator = Validator(client or FakeClient(), rsa_key, zone_id="zone-1")
    validator.refresh_metadata()
    return validator


def run(rsa_key, reading, client=None):
    return make_validator(rsa_key, client).process(message(rsa_key, reading))


def warnings_of(log) -> list[str]:
    return [r.getMessage() for r in log.records if r.levelno == logging.WARNING]


# decryption


def test_undecryptable_message_is_dropped(rsa_key):
    assert make_validator(rsa_key).process(b"not ciphertext") is None


def test_wrong_rsa_key_is_dropped(rsa_key):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert make_validator(rsa_key).process(message(other, sign(READING))) is None


def test_non_object_json_is_dropped(rsa_key):
    assert make_validator(rsa_key).process(encrypt(rsa_key, b"[1, 2]")) is None


# signature


def test_valid_signature_is_enriched_and_forwarded(rsa_key):
    signed = sign(READING)
    assert run(rsa_key, signed) == {**signed, "metadata": METADATA}


def test_der_encoded_key_is_accepted(rsa_key):
    der = public_b64(SIGNER, Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    assert run(rsa_key, sign(READING), FakeClient(keys={"pump-07": der})) is not None


def test_tampered_payload_is_dropped(rsa_key):
    assert run(rsa_key, {**sign(READING), "value": 99.0}) is None


def test_wrong_signing_key_is_dropped(rsa_key):
    assert run(rsa_key, sign(READING, Ed25519PrivateKey.generate())) is None


def test_missing_signature_is_dropped(rsa_key):
    assert run(rsa_key, READING) is None


@pytest.mark.parametrize("sig", ["not base64!", b64(b"short"), 123, None])
def test_malformed_signature_is_dropped(rsa_key, sig):
    assert run(rsa_key, {**READING, "sig": sig}) is None


def test_missing_device_id_is_dropped(rsa_key):
    assert run(rsa_key, sign({"value": 4.2, "seq": 42})) is None


# key lookup


@pytest.mark.parametrize(
    "client",
    [
        FakeClient(error=ConnectionError("down")),
        FakeClient(keys={}),  # twin returns None
        FakeClient(keys={"pump-07": "%%%"}),  # not base64
        FakeClient(keys={"pump-07": b64(b"x" * 10)}),  # not a key
    ],
)
def test_key_lookup_failure_is_dropped(rsa_key, client):
    assert run(rsa_key, sign(READING), client) is None


def test_key_is_requested_once_per_device(rsa_key):
    client = FakeClient()
    validator = make_validator(rsa_key, client)
    for _ in range(3):
        assert validator.process(message(rsa_key, sign(READING))) is not None
    assert client.key_calls == ["pump-07"]


def test_failed_lookup_is_not_cached(rsa_key):
    client = FakeClient(error=ConnectionError("down"))
    validator = make_validator(rsa_key, client)
    assert validator.process(message(rsa_key, sign(READING))) is None
    client.error = None
    assert validator.process(message(rsa_key, sign(READING))) is not None


# metadata


def test_list_devices_is_called_with_zone_and_rekeyed(rsa_key):
    client = FakeClient()
    validator = make_validator(rsa_key, client)
    assert client.list_calls == ["zone-1"]
    assert validator._metadata == {"pump-07": METADATA}


def test_unknown_device_is_dropped_and_logged(rsa_key, validator_log):
    other = Ed25519PrivateKey.generate()
    client = FakeClient(
        keys={"pump-07": public_b64(SIGNER), "valve-02": public_b64(other)}
    )
    reading = sign({**READING, "device_id": "valve-02"}, other)
    assert run(rsa_key, reading, client) is None
    assert any("valve-02 unknown device" in line for line in warnings_of(validator_log))


def test_refresh_replaces_the_cache(rsa_key):
    client = FakeClient()
    validator = make_validator(rsa_key, client)
    client.devices = [{**DEVICE, "max_val": 20.0}]
    assert validator.refresh_metadata() is True
    result = validator.process(message(rsa_key, sign(READING)))
    assert result is not None
    assert result["metadata"]["max_val"] == 20.0


def test_refresh_drops_removed_devices(rsa_key):
    client = FakeClient()
    validator = make_validator(rsa_key, client)
    client.devices = [{**DEVICE, "device_id": "valve-02"}]
    assert validator.refresh_metadata() is True
    assert validator.process(message(rsa_key, sign(READING))) is None


def test_service_failure_keeps_the_old_cache(rsa_key):
    client = FakeClient()
    validator = make_validator(rsa_key, client)
    client.list_error = ConnectionError("down")
    assert validator.refresh_metadata() is False
    assert validator.process(message(rsa_key, sign(READING))) is not None


def test_service_down_at_start_fails_closed(rsa_key):
    client = FakeClient(list_error=ConnectionError("down"))
    assert run(rsa_key, sign(READING), client) is None


@pytest.mark.parametrize("devices", ["oops", [{"device_id": 5}], [{}]])
def test_malformed_answer_keeps_the_old_cache(rsa_key, devices):
    client = FakeClient()
    validator = make_validator(rsa_key, client)
    client.devices = devices
    assert validator.refresh_metadata() is False
    assert validator.process(message(rsa_key, sign(READING))) is not None


def test_malformed_entry_is_skipped(rsa_key):
    client = FakeClient(devices=[DEVICE, {"device_id": "broken"}])
    validator = make_validator(rsa_key, client)
    assert validator._metadata == {"pump-07": METADATA}


def test_injected_metadata_is_a_copy(rsa_key):
    validator = make_validator(rsa_key)
    first = validator.process(message(rsa_key, sign(READING)))
    assert first is not None
    first["metadata"]["unit"] = "psi"
    second = validator.process(message(rsa_key, sign(READING)))
    assert second is not None
    assert second["metadata"]["unit"] == "bar"


# logging


def test_repeated_mismatch_logs_once_without_secrets(rsa_key, validator_log):
    validator = make_validator(rsa_key)
    tampered = {**sign(READING), "value": 99.0}
    for _ in range(5):
        validator.process(message(rsa_key, tampered))
    warnings = warnings_of(validator_log)
    assert len(warnings) == 1
    assert "signature mismatch" in warnings[0]
    assert tampered["sig"] not in warnings[0]
    assert public_b64(SIGNER) not in warnings[0]


def test_repeated_garbage_logs_once(rsa_key, validator_log):
    validator = make_validator(rsa_key)
    for _ in range(5):
        assert validator.process(b"not ciphertext") is None
    warnings = warnings_of(validator_log)
    assert len(warnings) == 1
    assert "undecryptable message" in warnings[0]


def test_repeated_missing_device_id_logs_once(rsa_key, validator_log):
    validator = make_validator(rsa_key)
    for _ in range(5):
        validator.process(message(rsa_key, sign({"value": 4.2, "seq": 42})))
    assert len(warnings_of(validator_log)) == 1
