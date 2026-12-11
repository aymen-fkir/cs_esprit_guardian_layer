"""Mock Twin Layer Service.

Simulates the Digital Twin layer (Layer 1):
1. Manages virtual IoT devices, physical limits, and containment status.
2. Generates realistic sensor telemetry batches for normal and anomaly scenarios.
3. Exposes MCP command tools for containment (Guardian) and actuation (Brain).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

# Ensure mocks/twin is importable
twin_dir = str(Path(__file__).parent)
if twin_dir not in sys.path:
    sys.path.insert(0, twin_dir)

import mcp_server  # noqa: E402
from city_simulation import MockCitySimulator  # noqa: E402

from guardian_layer.utils.schema import FlushedBatch, Metadata, Sensor  # noqa: E402

logger = logging.getLogger("mock.twin")


class MockTwinService:
    """Mock Digital Twin service providing simulated IoT devices, broker emission,
    telemetry-confirmation subscriber, and MCP tool execution.
    """

    def __init__(self, seed: int = 42, run_id: str | None = None):
        self.simulator = MockCitySimulator(seed=seed)
        mcp_server.set_active_simulator(self.simulator)
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.device_trust_status: dict[str, str] = {}
        self.confirmation_history: list[dict[str, Any]] = []
        self.sent_telemetry_history: list[dict[str, Any]] = []

    def _reading_id(self, sensor_id: str, seq: int) -> str:
        """Build a run-scoped reading_id so consecutive producer runs never collide."""
        return f"r-{self.run_id}-{sensor_id}-{seq}"

    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        """ToolClient interface used by Guardian's ActionExecutor and Brain."""
        func = getattr(mcp_server, name, None)
        if func is None or not callable(func):
            raise AttributeError(f"Twin MCP server has no tool {name}")
        return func(**args)

    # -------------------------------------------------------------------------
    # Twin Broker Communication (Producer & Confirmation Listener)
    # -------------------------------------------------------------------------

    def send_telemetry_to_broker(
        self,
        batch: FlushedBatch,
        producer: Any = None,
        topic: str = "telemetry-validated",
        flush: bool = True,
        on_delivery: Any = None,
        encryptor: Any = None,
        payload_format: str | None = None,
        sign_readings: bool | None = None,
    ) -> int:
        """Send generated telemetry batch to Kafka message broker topic."""
        resolved_format = (
            payload_format
            if payload_format is not None
            else ("twin" if topic == "telemetry-ingest" else "sensor")
        )
        should_sign = (
            sign_readings
            if sign_readings is not None
            else _env_bool("TWIN_SIGN_READINGS", True)
        )
        signer = self.simulator.sign_payload if should_sign else None
        sent_count = 0
        for idx, r in enumerate(batch.readings, start=1):
            if resolved_format == "twin" and isinstance(r, Sensor):
                payload = _sensor_to_twin_payload(r, idx, signer=signer)
            else:
                payload = (
                    r.model_dump_json() if hasattr(r, "model_dump_json") else str(r)
                )
            if encryptor is not None:
                payload = encryptor(payload)
            if producer is not None:
                data_bytes = (
                    payload.encode("utf-8")
                    if isinstance(payload, str)
                    else json.dumps(payload).encode("utf-8")
                )
                key_bytes = r.sensor_id.encode("utf-8")
                produce_kwargs: dict[str, Any] = {
                    "topic": topic,
                    "key": key_bytes,
                    "value": data_bytes,
                }
                if on_delivery is not None:
                    produce_kwargs["on_delivery"] = on_delivery

                while True:
                    try:
                        producer.produce(**produce_kwargs)
                        break
                    except BufferError:
                        if hasattr(producer, "poll"):
                            producer.poll(0.1)
                        else:
                            raise

                if idx % 250 == 0 and hasattr(producer, "poll"):
                    producer.poll(0)
            sent_count += 1

        self.sent_telemetry_history.append(
            {
                "batch_id": batch.id,
                "sensor_id": batch.sensor_id,
                "count": sent_count,
                "topic": topic,
                "timestamp": datetime.now(UTC),
            }
        )
        if producer is not None:
            if hasattr(producer, "poll"):
                producer.poll(0)
            if flush and hasattr(producer, "flush"):
                remaining = producer.flush(30)
                if remaining:
                    raise RuntimeError(
                        f"{remaining} Kafka messages failed to flush within timeout"
                    )
        return sent_count

    def on_telemetry_confirmation(self, confirmation: dict[str, Any]) -> str:
        """Twin listens on broker topic 'telemetry-confirmation'.

        Returns 'trusted message' if trusted or 'not trusted' if rejected.
        """
        device_id = confirmation.get("device_id", "unknown")
        is_trusted = bool(
            confirmation.get("trusted", confirmation.get("state") == "TRUSTED")
        )
        self.confirmation_history.append(confirmation)
        if is_trusted:
            self.device_trust_status[device_id] = "trusted"
            return "trusted message"
        else:
            self.device_trust_status[device_id] = "not trusted"
            return "not trusted"

    # -------------------------------------------------------------------------
    # Twin State & Containment Tools
    # -------------------------------------------------------------------------

    def get_device_state(self, device_id: str) -> dict[str, Any] | None:
        """Fetch current operational state and containment status from Twin."""
        return mcp_server.get_device_state(device_id)

    def isolate_device(self, device_id: str) -> dict[str, Any]:
        """Isolate device from actuation and mark telemetry status as 'isolated'."""
        return mcp_server.isolate_device(device_id)

    def quarantine_device(self, device_id: str) -> dict[str, Any]:
        """Quarantine device and mark status as 'quarantined'."""
        return mcp_server.quarantine_device(device_id)

    def reinstate_device(self, device_id: str) -> dict[str, Any]:
        """Reinstate device back to operational status 'ok'."""
        return mcp_server.reinstate_device(device_id)

    def rollback_reading(self, reading_id: str) -> dict[str, Any]:
        """Roll back and flag a falsified reading as 'rolled_back'."""
        return mcp_server.rollback_reading(reading_id)

    def set_valve(self, device_id: str, target_state: str) -> dict[str, Any]:
        """Actuate flood-control drainage valve (e.g. 'open', 'closed')."""
        return mcp_server.set_valve(device_id, target_state)

    def switch_grid(self, device_id: str, target_state: str) -> dict[str, Any]:
        """Modulate electrical power grid feeder or load shedding state."""
        return mcp_server.switch_grid(device_id, target_state)

    def set_signal_plan(self, device_id: str, target_state: str) -> dict[str, Any]:
        """Actuate traffic signal timing plan (e.g. 'green_wave', 'normal')."""
        return mcp_server.set_signal_plan(device_id, target_state)

    def dispatch(self, incident_type: str, zone_id: str) -> dict[str, Any]:
        """Dispatch municipal emergency response or technician units to a zone."""
        return mcp_server.dispatch(incident_type, zone_id)

    # -------------------------------------------------------------------------
    # Scenario Telemetry Batch Generators
    # -------------------------------------------------------------------------

    def generate_normal_batch(
        self,
        batch_id: str = "batch-normal",
        sensor_id: str = "z1-wl1",
        count: int = 100,
        seq_offset: int = 0,
    ) -> FlushedBatch:
        """Scenario 1: Clean, nominal telemetry operating within normal bounds."""
        now = datetime.now(UTC)
        readings = [
            Sensor(
                reading_id=self._reading_id(sensor_id, seq_offset + i + 1),
                sensor_id=sensor_id,
                cluster_id="water_level",
                timestamp=now - timedelta(seconds=count - i),
                value=3.2 + 0.1 * np.sin(i / 10.0),
                unit="m",
                status="ok",
                metadata=Metadata(
                    lat=36.8,
                    lon=10.18,
                    packet_order=seq_offset + i + 1,
                    type="water_level",
                    lower_range=0.0,
                    upper_range=12.0,
                    zone_id="zone-1",
                ),
            )
            for i in range(count)
        ]
        return FlushedBatch(
            id=batch_id,
            sensor_id=sensor_id,
            readings=tuple(readings),
            flushed_at=now,
        )

    def generate_out_of_range_batch(
        self,
        batch_id: str = "batch-oor",
        sensor_id: str = "z1-wl1",
        count: int = 100,
        seq_offset: int = 0,
    ) -> FlushedBatch:
        """Scenario 2: Value breaches physical limits (e.g. 15.5m > 12.0m)."""
        now = datetime.now(UTC)
        readings = [
            Sensor(
                reading_id=self._reading_id(sensor_id, seq_offset + i + 1),
                sensor_id=sensor_id,
                cluster_id="water_level",
                timestamp=now - timedelta(seconds=count - i),
                value=15.5 if i >= count - 10 else 3.2,
                unit="m",
                status="ok",
                metadata=Metadata(
                    lat=36.8,
                    lon=10.18,
                    packet_order=seq_offset + i + 1,
                    type="water_level",
                    lower_range=0.0,
                    upper_range=12.0,
                    zone_id="zone-1",
                ),
            )
            for i in range(count)
        ]
        return FlushedBatch(
            id=batch_id,
            sensor_id=sensor_id,
            readings=tuple(readings),
            flushed_at=now,
        )

    def generate_stale_down_batch(
        self,
        batch_id: str = "batch-down",
        sensor_id: str = "z2-wl2",
        count: int = 20,
        seq_offset: int = 0,
    ) -> FlushedBatch:
        """Scenario 3: Sensor ceased transmitting 120s ago (>60s silence)."""
        now = datetime.now(UTC)
        old_start = now - timedelta(seconds=120)
        readings = [
            Sensor(
                reading_id=self._reading_id(sensor_id, seq_offset + i + 1),
                sensor_id=sensor_id,
                cluster_id="water_level",
                timestamp=old_start + timedelta(seconds=i),
                value=2.8,
                unit="m",
                status="ok",
                metadata=Metadata(
                    lat=36.8,
                    lon=10.18,
                    packet_order=seq_offset + i + 1,
                    type="water_level",
                    lower_range=0.0,
                    upper_range=12.0,
                    zone_id="zone-2",
                ),
            )
            for i in range(count)
        ]
        return FlushedBatch(
            id=batch_id,
            sensor_id=sensor_id,
            readings=tuple(readings),
            flushed_at=now,
        )

    def generate_spoofed_spatial_batch(
        self,
        batch_id: str = "batch-spoof",
        target_sensor_id: str = "z1-wl1",
        count: int = 20,
        seq_offset: int = 0,
    ) -> FlushedBatch:
        """Scenario 4: 4 sensors in cluster; peers report 2.8m, target reports 8.5m."""
        now = datetime.now(UTC)
        readings: list[Sensor] = []
        peer_ids = ["z1-wl2", "z2-wl1", "z2-wl2"]
        for i in range(count):
            seq = seq_offset + i + 1
            t = now - timedelta(seconds=count - i)
            # Peers
            for p_id in peer_ids:
                readings.append(
                    Sensor(
                        reading_id=self._reading_id(p_id, seq),
                        sensor_id=p_id,
                        cluster_id="water_level",
                        timestamp=t,
                        value=2.8,
                        unit="m",
                        status="ok",
                        metadata=Metadata(
                            lat=36.8,
                            lon=10.18,
                            packet_order=seq,
                            type="water_level",
                            lower_range=0.0,
                            upper_range=12.0,
                            zone_id="zone-1",
                        ),
                    )
                )
            # Spoofed sensor
            readings.append(
                Sensor(
                    reading_id=self._reading_id(target_sensor_id, seq),
                    sensor_id=target_sensor_id,
                    cluster_id="water_level",
                    timestamp=t,
                    value=8.5,
                    unit="m",
                    status="ok",
                    metadata=Metadata(
                        lat=36.8,
                        lon=10.18,
                        packet_order=seq,
                        type="water_level",
                        lower_range=0.0,
                        upper_range=12.0,
                        zone_id="zone-1",
                    ),
                )
            )
        return FlushedBatch(
            id=batch_id,
            sensor_id=target_sensor_id,
            readings=tuple(readings),
            flushed_at=now,
        )

    def generate_jitter_malfunction_batch(
        self,
        batch_id: str = "batch-malfunction",
        sensor_id: str = "z3-tc1",
        count: int = 100,
        seq_offset: int = 0,
    ) -> FlushedBatch:
        """Scenario 5: Step pulses classified as sensor_malfunction."""
        now = datetime.now(UTC)
        readings = [
            Sensor(
                reading_id=self._reading_id(sensor_id, seq_offset + i + 1),
                sensor_id=sensor_id,
                cluster_id="traffic_camera",
                timestamp=now - timedelta(seconds=count - i),
                value=100.0 if (i // 5) % 2 == 0 else 10.0,
                unit="veh/min",
                status="ok",
                metadata=Metadata(
                    lat=36.8,
                    lon=10.18,
                    packet_order=seq_offset + i + 1,
                    type="traffic_camera",
                    lower_range=0.0,
                    upper_range=200.0,
                    zone_id="zone-3",
                ),
            )
            for i in range(count)
        ]
        return FlushedBatch(
            id=batch_id,
            sensor_id=sensor_id,
            readings=tuple(readings),
            flushed_at=now,
        )

    def generate_corrupted_not_sensor_batch(
        self,
        batch_id: str = "batch-notsensor",
        sensor_id: str = "z4-tc1",
        count: int = 100,
        seq_offset: int = 0,
    ) -> FlushedBatch:
        """Scenario 6: Non-physical synthetic flatline classified as not_sensor_data."""
        now = datetime.now(UTC)
        readings = [
            Sensor(
                reading_id=self._reading_id(sensor_id, seq_offset + i + 1),
                sensor_id=sensor_id,
                cluster_id="traffic_camera",
                timestamp=now - timedelta(seconds=count - i),
                value=42.0 + (0.01 if i % 2 == 0 else -0.01),
                unit="veh/min",
                status="ok",
                metadata=Metadata(
                    lat=36.8,
                    lon=10.18,
                    packet_order=seq_offset + i + 1,
                    type="traffic_camera",
                    lower_range=0.0,
                    upper_range=200.0,
                    zone_id="zone-4",
                ),
            )
            for i in range(count)
        ]
        return FlushedBatch(
            id=batch_id,
            sensor_id=sensor_id,
            readings=tuple(readings),
            flushed_at=now,
        )

    def generate_bulk_batch(
        self,
        count: int = 5000,
        scenario: str = "normal",
        batch_id: str = "batch-bulk",
        sensor_id: str = "z1-wl1",
        interval_seconds: float = 0.2,
        seq_offset: int = 0,
        start_time: datetime | None = None,
    ) -> FlushedBatch:
        """Generate ``count`` readings following the mock twin's ``Sensor`` schema."""
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")

        normalized = scenario.strip().lower()
        if normalized == "out_of_range":
            return self.generate_out_of_range_batch(
                batch_id=batch_id,
                sensor_id=sensor_id,
                count=count,
                seq_offset=seq_offset,
            )
        if normalized == "stale_down":
            return self.generate_stale_down_batch(
                batch_id=batch_id,
                sensor_id=sensor_id,
                count=count,
                seq_offset=seq_offset,
            )
        if normalized == "spoofed":
            iterations = max(1, (count + 3) // 4)
            batch = self.generate_spoofed_spatial_batch(
                batch_id=batch_id,
                target_sensor_id=sensor_id,
                count=iterations,
                seq_offset=seq_offset,
            )
            return FlushedBatch(
                id=batch.id,
                sensor_id=batch.sensor_id,
                readings=batch.readings[:count],
                flushed_at=batch.flushed_at,
            )
        if normalized == "malfunction":
            return self.generate_jitter_malfunction_batch(
                batch_id=batch_id,
                sensor_id=sensor_id,
                count=count,
                seq_offset=seq_offset,
            )
        if normalized == "not_sensor":
            return self.generate_corrupted_not_sensor_batch(
                batch_id=batch_id,
                sensor_id=sensor_id,
                count=count,
                seq_offset=seq_offset,
            )
        if normalized not in ("normal", "mixed"):
            raise ValueError(
                f"Unsupported scenario {scenario!r}; expected one of "
                "normal, mixed, out_of_range, stale_down, "
                "spoofed, malfunction, not_sensor"
            )

        now = datetime.now(UTC)
        origin = (
            start_time
            if start_time is not None
            else now - timedelta(seconds=count * interval_seconds)
        )
        water_profiles = [
            ("z1-wl1", "zone-1", 3.2),
            ("z1-wl2", "zone-1", 2.9),
            ("z2-wl1", "zone-2", 3.0),
            ("z2-wl2", "zone-2", 2.8),
        ]
        readings: list[Sensor] = []
        for i in range(count):
            global_idx = seq_offset + i
            seq = global_idx + 1
            ts = min(origin + timedelta(seconds=seq * interval_seconds), now)
            if normalized == "mixed" and global_idx % 20 == 17:
                sid, zone_id = "z3-tc1", "zone-3"
                cluster_id = "traffic_camera"
                unit = "veh/min"
                lo, hi = 0.0, 200.0
                value = 100.0 if (global_idx // 5) % 2 == 0 else 10.0
            elif normalized == "mixed" and global_idx % 20 == 18:
                sid, zone_id = "z4-tc1", "zone-4"
                cluster_id = "traffic_camera"
                unit = "veh/min"
                lo, hi = 0.0, 200.0
                value = 42.0 + (0.01 if global_idx % 2 == 0 else -0.01)
            elif normalized == "mixed" and global_idx % 20 == 19:
                sid, zone_id, _ = water_profiles[global_idx % len(water_profiles)]
                cluster_id = "water_level"
                unit = "m"
                lo, hi = 0.0, 12.0
                value = 15.5
            else:
                sid, zone_id, base = water_profiles[global_idx % len(water_profiles)]
                if sensor_id and sensor_id != "z1-wl1" and normalized == "normal":
                    sid = sensor_id
                cluster_id = "water_level"
                unit = "m"
                lo, hi = 0.0, 12.0
                value = base + 0.1 * float(np.sin(global_idx / 10.0))

            readings.append(
                Sensor(
                    reading_id=self._reading_id(sid, seq),
                    sensor_id=sid,
                    cluster_id=cluster_id,
                    timestamp=ts,
                    value=value,
                    unit=unit,
                    status="ok",
                    metadata=Metadata(
                        lat=36.8,
                        lon=10.18,
                        packet_order=seq,
                        type=cluster_id,
                        lower_range=lo,
                        upper_range=hi,
                        zone_id=zone_id,
                    ),
                )
            )

        return FlushedBatch(
            id=batch_id,
            sensor_id=sensor_id,
            readings=tuple(readings),
            flushed_at=now,
        )


def _sensor_to_twin_payload(
    reading: Sensor,
    fallback_seq: int,
    signer: Any = None,
) -> str:
    """Serialize a Sensor into TwinSensorReading JSON for telemetry-ingest."""
    meta = reading.metadata
    seq = meta.packet_order if meta is not None else fallback_seq
    location: dict[str, Any] | str | None = None
    if meta is not None and meta.lat is not None and meta.lon is not None:
        location = {"lat": meta.lat, "lon": meta.lon}
    elif meta is not None and meta.zone_id:
        location = meta.zone_id

    payload: dict[str, Any] = {
        "device_id": reading.sensor_id,
        "device_type": reading.cluster_id,
        "reading_id": reading.reading_id
        or f"r-{uuid.uuid4().hex[:8]}-{reading.sensor_id}-{seq}",
        "value": reading.value,
        "unit": reading.unit,
        "ts": reading.timestamp.isoformat(),
        "seq": seq,
        "status": reading.status,
        "location": location,
    }
    if meta is not None:
        if meta.zone_id:
            payload["zone_id"] = meta.zone_id
        if meta.lower_range is not None:
            payload["lower_range"] = meta.lower_range
        if meta.upper_range is not None:
            payload["upper_range"] = meta.upper_range
    if signer is not None:
        try:
            payload["sig"] = signer(reading.sensor_id, payload)
        except KeyError:
            # Unknown/rogue devices have no registered Ed25519 key to sign with.
            pass
    return json.dumps(payload)


def _is_prod() -> bool:
    return os.getenv("ENVIRONMENT", "dev").strip().lower() == "prod"


def _vault_secrets_dir() -> str:
    return os.getenv("VAULT_SECRETS_DIR", "/vault/secrets").strip() or "/vault/secrets"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _read_kafka_password(username: str = "twin") -> str:
    password_file = os.getenv("KAFKA_PASSWORD_FILE", "").strip()
    if not password_file:
        if _is_prod():
            password_file = f"{_vault_secrets_dir()}/broker/kafka/{username}.password"
        else:
            env_password = os.getenv("KAFKA_PASSWORD", "").strip()
            if env_password:
                return env_password
            fallback = Path("/run/secrets/kafka_twin_password")
            if fallback.is_file():
                password_file = str(fallback)
    if password_file:
        path = Path(password_file)
        if not path.exists():
            raise RuntimeError(f"KAFKA_PASSWORD_FILE does not exist: {password_file}")
        return path.read_text(encoding="utf-8").strip()
    return os.getenv("KAFKA_PASSWORD", "").strip()


def _build_jwe_encryptor():
    """Return a Twin -> Guardian JWE encryptor in prod, or None outside prod."""
    if not _is_prod() or not _env_bool("JWE_ENCRYPT_OUTPUT", True):
        return None
    from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation import (
        crypto,
    )

    VaultJweKeyRing = crypto.VaultJweKeyRing

    vault_dir = _vault_secrets_dir()
    peer = os.getenv("JWE_OUTPUT_PEER", "guardian").strip().lower()
    grace_s = float(os.getenv("VAULT_ROTATION_GRACE_SECONDS", "3600"))
    keyring = VaultJweKeyRing(vault_dir, owner="twin", rotation_grace_s=grace_s)
    return lambda plaintext: keyring.encrypt_for_peer(plaintext, peer=peer)


def build_kafka_producer_config_from_env(
    bootstrap_override: str | None = None,
) -> dict[str, Any]:
    """Build confluent_kafka.Producer configuration from environment variables."""
    bootstrap = (
        bootstrap_override
        or os.getenv("KAFKA_BOOTSTRAP")
        or os.getenv("KAFKA_BOOTSTRAP_SERVERS")
        or "kafka-1:19094,kafka-2:19094,kafka-3:19094"
    )
    security_protocol = os.getenv("KAFKA_SECURITY_PROTOCOL", "SASL_SSL").strip()
    conf: dict[str, Any] = {
        "bootstrap.servers": bootstrap,
        "client.id": os.getenv("KAFKA_CLIENT_ID", "mock-twin-producer"),
        "acks": os.getenv("KAFKA_ACKS", "all"),
        "compression.type": os.getenv("KAFKA_COMPRESSION_TYPE", "lz4"),
        "linger.ms": int(os.getenv("KAFKA_LINGER_MS", "20")),
        "batch.size": int(os.getenv("KAFKA_BATCH_SIZE_BYTES", "65536")),
        "batch.num.messages": int(os.getenv("KAFKA_BATCH_NUM_MESSAGES", "5000")),
        "queue.buffering.max.messages": int(
            os.getenv("KAFKA_QUEUE_BUFFERING_MAX_MESSAGES", "500000")
        ),
    }

    if security_protocol and security_protocol.upper() != "PLAINTEXT":
        conf["security.protocol"] = security_protocol
        if "SASL" in security_protocol.upper():
            username = (
                os.getenv("KAFKA_USERNAME") or os.getenv("KAFKA_USER") or "twin"
            ).strip()
            password = _read_kafka_password(username)
            if not password:
                raise RuntimeError(
                    "KAFKA_PASSWORD_FILE (or KAFKA_PASSWORD) must be set when "
                    f"KAFKA_SECURITY_PROTOCOL={security_protocol}"
                )
            conf["sasl.mechanism"] = os.getenv("KAFKA_SASL_MECHANISM", "PLAIN").strip()
            conf["sasl.username"] = username
            conf["sasl.password"] = password
        if "SSL" in security_protocol.upper():
            ca_location = os.getenv("KAFKA_SSL_CA_LOCATION", "").strip()
            if not ca_location:
                ca_location = (
                    f"{_vault_secrets_dir()}/broker/kafka/ca.crt"
                    if _is_prod()
                    else "/etc/kafka/secrets/ca.crt"
                )
            if ca_location:
                conf["ssl.ca.location"] = ca_location

    return conf


def check_kafka_health(
    conf: dict[str, Any],
    topic: str,
    timeout_s: float = 10.0,
    *,
    wait_s: float = 0.0,
    poll_interval_s: float = 3.0,
) -> None:
    """Verify Kafka brokers are reachable, authenticated, and topic has healthy ISRs.

    When ``wait_s > 0``, retries until the deadline so cold-start races with
    ``kafka-init`` (topic creation and ACL provisioning) succeed cleanly.
    """
    from confluent_kafka.admin import AdminClient

    admin_keys = (
        "bootstrap.servers",
        "client.id",
        "security.protocol",
        "sasl.mechanism",
        "sasl.username",
        "sasl.password",
        "ssl.ca.location",
    )
    admin_conf = {k: conf[k] for k in admin_keys if k in conf}
    admin = AdminClient(admin_conf)
    deadline = time.monotonic() + max(0.0, wait_s)

    while True:
        try:
            metadata = admin.list_topics(topic=topic, timeout=timeout_s)

            if not metadata.brokers:
                raise RuntimeError("No Kafka brokers returned in cluster metadata")

            topic_meta = metadata.topics.get(topic)
            if topic_meta is None or topic_meta.error is not None:
                err = topic_meta.error if topic_meta is not None else "topic not found"
                raise RuntimeError(f"Kafka topic {topic!r} unhealthy or missing: {err}")

            if not topic_meta.partitions:
                raise RuntimeError(f"Kafka topic {topic!r} has no partitions")

            unhealthy = [
                pid for pid, pmeta in topic_meta.partitions.items() if not pmeta.isrs
            ]
            if unhealthy:
                raise RuntimeError(
                    f"Kafka topic {topic!r} has partitions with no ISR: {unhealthy}"
                )

            logger.info(
                "Kafka healthcheck passed: brokers=%d topic=%s "
                "partitions=%d bootstrap=%s",
                len(metadata.brokers),
                topic,
                len(topic_meta.partitions),
                conf["bootstrap.servers"],
            )
            return
        except Exception as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            sleep_s = min(poll_interval_s, remaining)
            logger.warning(
                "Kafka healthcheck not ready yet (%s); retrying in %.1fs...",
                exc,
                sleep_s,
            )
            time.sleep(sleep_s)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=os.getenv("TWIN_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    parser = argparse.ArgumentParser(
        description=(
            "Publish mock twin telemetry batches to Kafka using the Twin Sensor schema."
        )
    )
    parser.add_argument(
        "--count",
        type=int,
        default=int(os.getenv("TWIN_MESSAGE_COUNT", "5000")),
        help="Total number of telemetry messages to publish (e.g. 5000-10000).",
    )
    parser.add_argument(
        "--scenario",
        default=os.getenv("TWIN_SCENARIO", "normal"),
        choices=[
            "normal",
            "mixed",
            "out_of_range",
            "stale_down",
            "spoofed",
            "malfunction",
            "not_sensor",
        ],
        help="Telemetry scenario pattern to generate.",
    )
    parser.add_argument(
        "--sensor-id",
        default=os.getenv("TWIN_SENSOR_ID", "z1-wl1"),
        help="Primary sensor_id for single-sensor or target scenarios.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("TWIN_BATCH_SIZE", "500")),
        help="Messages generated and flushed per chunk.",
    )
    parser.add_argument(
        "--delay-ms",
        type=int,
        default=int(os.getenv("TWIN_DELAY_MS", "0")),
        help="Optional pause in milliseconds between chunks.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=float(os.getenv("TWIN_DURATION_SECONDS", "0")),
        help="Run sustained streaming for N seconds (0 disables timed mode).",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=float(os.getenv("TWIN_RATE", "0")),
        help="Target message rate in msg/s for timed or paced mode (0 = unthrottled).",
    )
    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=float(os.getenv("TWIN_INTERVAL_SECONDS", "0.2")),
        help="Timestamp step in seconds between consecutive readings.",
    )
    parser.add_argument(
        "--topic",
        default=os.getenv("KAFKA_TOPIC", "telemetry-ingest"),
        help="Target Kafka topic.",
    )
    parser.add_argument(
        "--bootstrap",
        default=None,
        help="Override KAFKA_BOOTSTRAP / KAFKA_BOOTSTRAP_SERVERS.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.getenv("TWIN_SEED", "42")),
        help="Random/simulator seed.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        default=False,
        help="Check Kafka broker and target topic health, then exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=_env_bool("TWIN_DRY_RUN", False),
        help="Generate and validate messages without connecting to Kafka.",
    )
    args = parser.parse_args(argv)

    if args.check_only:
        producer_conf = build_kafka_producer_config_from_env(args.bootstrap)
        check_kafka_health(
            producer_conf,
            topic=args.topic,
            timeout_s=float(os.getenv("KAFKA_HEALTHCHECK_TIMEOUT", "10")),
            wait_s=float(os.getenv("KAFKA_HEALTHCHECK_WAIT_SECONDS", "90")),
        )
        return 0

    if args.count <= 0:
        parser.error("--count must be a positive integer")
    if args.batch_size <= 0:
        parser.error("--batch-size must be a positive integer")

    twin = MockTwinService(seed=args.seed)
    encryptor = _build_jwe_encryptor()
    if encryptor is not None:
        logger.info(
            "Mock twin JWE encryption ENABLED (ENVIRONMENT=prod, peer=%s, vault=%s)",
            os.getenv("JWE_OUTPUT_PEER", "guardian").strip().lower(),
            _vault_secrets_dir(),
        )
    else:
        logger.info(
            "Mock twin JWE encryption disabled (ENVIRONMENT=%s)",
            os.getenv("ENVIRONMENT", "dev"),
        )
    producer = None
    delivery_errors: list[str] = []
    delivered_count = 0

    def _on_delivery(err: Any, _msg: Any) -> None:
        nonlocal delivered_count
        if err is not None:
            if len(delivery_errors) < 10:
                delivery_errors.append(str(err))
        else:
            delivered_count += 1

    if not args.dry_run:
        from confluent_kafka import Producer

        producer_conf = build_kafka_producer_config_from_env(args.bootstrap)
        logger.info(
            "Connecting mock twin producer: bootstrap=%s topic=%s protocol=%s user=%s",
            producer_conf["bootstrap.servers"],
            args.topic,
            producer_conf.get("security.protocol", "PLAINTEXT"),
            producer_conf.get("sasl.username", "<none>"),
        )
        producer = Producer(producer_conf)
    else:
        logger.info("Running mock twin in DRY-RUN mode (no Kafka broker connection)")

    started = time.monotonic()
    total_sent = 0
    batch_num = 0

    if args.duration > 0:
        target_rate = args.rate if args.rate > 0 else 5000.0
        tick_seconds = 0.1
        per_tick = max(1, round(target_rate * tick_seconds))
        end_at = started + args.duration
        next_log_at = started + 5.0
        logger.info(
            "Starting timed mock twin run: duration=%.1fs target_rate=%.0f msg/s "
            "tick_batch=%d topic=%s scenario=%s",
            args.duration,
            target_rate,
            per_tick,
            args.topic,
            args.scenario,
        )
        while True:
            now_mono = time.monotonic()
            if now_mono >= end_at:
                break
            batch_num += 1
            batch = twin.generate_bulk_batch(
                count=per_tick,
                scenario=args.scenario,
                batch_id=f"batch-timed-{batch_num}",
                sensor_id=args.sensor_id,
                interval_seconds=args.interval_seconds,
                seq_offset=total_sent,
            )
            sent = twin.send_telemetry_to_broker(
                batch,
                producer=producer,
                topic=args.topic,
                flush=False,
                on_delivery=_on_delivery if producer is not None else None,
                encryptor=encryptor,
            )
            total_sent += sent
            if now_mono >= next_log_at:
                elapsed_so_far = max(now_mono - started, 1e-6)
                logger.info(
                    "Progress: elapsed=%.1fs sent=%d delivered=%d rate=%.1f msg/s",
                    elapsed_so_far,
                    total_sent,
                    delivered_count if producer is not None else total_sent,
                    total_sent / elapsed_so_far,
                )
                next_log_at += 5.0

            target_next = started + batch_num * tick_seconds
            sleep_for = min(target_next, end_at) - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)

        if producer is not None:
            remaining = producer.flush(60)
            if remaining:
                raise RuntimeError(
                    f"{remaining} Kafka messages failed to flush after timed run"
                )
    else:
        stream_start = datetime.now(UTC) - timedelta(
            seconds=args.count * args.interval_seconds
        )
        while total_sent < args.count:
            chunk_size = min(args.batch_size, args.count - total_sent)
            batch_num += 1
            batch = twin.generate_bulk_batch(
                count=chunk_size,
                scenario=args.scenario,
                batch_id=f"batch-bulk-{batch_num}",
                sensor_id=args.sensor_id,
                interval_seconds=args.interval_seconds,
                seq_offset=total_sent,
                start_time=stream_start,
            )
            sent = twin.send_telemetry_to_broker(
                batch,
                producer=producer,
                topic=args.topic,
                flush=True,
                on_delivery=_on_delivery if producer is not None else None,
                encryptor=encryptor,
            )
            total_sent += sent
            logger.info(
                "Batch %d published: %d/%d messages (topic=%s, scenario=%s)",
                batch_num,
                total_sent,
                args.count,
                args.topic,
                args.scenario,
            )
            if args.delay_ms > 0 and total_sent < args.count:
                time.sleep(args.delay_ms / 1000.0)

    elapsed = max(time.monotonic() - started, 1e-6)
    rate = total_sent / elapsed
    if delivery_errors:
        raise RuntimeError(
            f"Kafka delivery failed for some messages; sample errors: {delivery_errors}"
        )

    logger.info(
        "Mock twin finished: sent=%d delivered=%d elapsed=%.2fs rate=%.1f msg/s",
        total_sent,
        delivered_count if producer is not None else total_sent,
        elapsed,
        rate,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
