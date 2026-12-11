# Kafka Broker Client & ACL Guide (`SASL_SSL`)

This guide explains how external teams (**Digital Twin**, **City Brain**, and **Guardian** services) authenticate, produce, and consume messages over TLS (`SASL_SSL`) against the Guardian Kafka cluster.

> [!IMPORTANT]
> Never commit broker endpoints, CA files, or credentials to Git. Pass `KAFKA_BOOTSTRAP`, `KAFKA_SSL_CA_LOCATION`, and `KAFKA_PASSWORD_FILE` (or environment variables) at runtime.

---

## 1. Connection & Security Settings

Every client connection must use **TLS + SASL/PLAIN**:

| Setting | Value / Placeholder | Notes |
| :--- | :--- | :--- |
| `bootstrap.servers` | `<BROKER_HOST_1>:<PORT_1>,<BROKER_HOST_2>:<PORT_2>,<BROKER_HOST_3>:<PORT_3>` | From `KAFKA_BOOTSTRAP` environment variable |
| `security.protocol` | `SASL_SSL` | Encrypted TLS transport + SASL auth |
| `sasl.mechanism` | `PLAIN` | Authenticated via role username + hex password |
| `sasl.username` | `<ROLE_USERNAME>` | One of `twin`, `brain`, `guardian`, `action_taker`, `broadcast`, `admin` |
| `sasl.password` | `<PASSWORD_FROM_SECRET_FILE>` | Read from `KAFKA_PASSWORD_FILE` (never hardcoded) |
| `ssl.ca.location` | `<PATH_TO_CA_CERT>` | Path to `ca.crt` (`ssl.truststore.type=PEM` for Java/Flink) |
| `compression.type` | `lz4` | Recommended on all producers |

---

## 2. Example 1 — Digital Twin Producer (`User:twin` → `telemetry-ingest`)

The `twin` role is authorized to **Write/Describe** on `telemetry-ingest`.

### Python (`confluent-kafka`) Producer Example

```python
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from confluent_kafka import Producer


def read_secret(env_var: str = "KAFKA_PASSWORD_FILE") -> str:
    path = os.environ[env_var]
    return Path(path).read_text(encoding="utf-8").strip()


producer = Producer(
    {
        "bootstrap.servers": os.environ["KAFKA_BOOTSTRAP"],
        "security.protocol": "SASL_SSL",
        "sasl.mechanism": "PLAIN",
        "sasl.username": os.getenv("KAFKA_USERNAME", "twin"),
        "sasl.password": read_secret("KAFKA_PASSWORD_FILE"),
        "ssl.ca.location": os.environ["KAFKA_SSL_CA_LOCATION"],
        "acks": "all",
        "compression.type": "lz4",
    }
)

# Payload following the TwinSensorReading schema expected on telemetry-ingest
message = {
    "reading_id": "r-z1-wl1-1",
    "device_id": "z1-wl1",
    "device_type": "water_level",
    "value": 3.25,
    "unit": "m",
    "ts": datetime.now(UTC).isoformat(),
    "seq": 1,
    "status": "ok",
    "location": {"lat": 36.8, "lon": 10.18},
}


def on_delivery(err, msg):
    if err is not None:
        print(f"Delivery failed: {err}")
    else:
        print(f"Delivered to {msg.topic()}[{msg.partition()}]@{msg.offset()}")


producer.produce(
    topic=os.getenv("KAFKA_TOPIC", "telemetry-ingest"),
    key=message["device_id"].encode("utf-8"),
    value=json.dumps(message).encode("utf-8"),
    on_delivery=on_delivery,
)
producer.flush(timeout=10)
```

### Mock Twin Bulk Producer (Docker Compose)

You can also send `5000`–`10000+` mock twin messages (or timed load) using [`docker-compose.mock.yml`](../compose/services/compose.mock-twin.yml) with environment variables:

```bash
KAFKA_BOOTSTRAP="<BROKER_1>:<PORT_1>,<BROKER_2>:<PORT_2>,<BROKER_3>:<PORT_3>" \
KAFKA_SSL_CA_HOST_PATH="<LOCAL_PATH_TO_CA_CRT>" \
KAFKA_TOPIC="telemetry-ingest" \
TWIN_MESSAGE_COUNT=5000 \
docker compose -f docker-compose.mock.yml up
```

---

## 3. Example 2 — City Brain Consumer (`User:brain` ← `<TOPIC>`)

The `brain` role is authorized to **Read/Describe** on `telemetry-validated` and `telemetry-confirmation` using consumer group **`brain-processor`**.

### Python (`confluent-kafka`) Consumer Example

```python
import json
import os
from pathlib import Path

from confluent_kafka import Consumer, KafkaError


def read_secret(env_var: str = "KAFKA_PASSWORD_FILE") -> str:
    path = os.environ[env_var]
    return Path(path).read_text(encoding="utf-8").strip()


topic = os.getenv("KAFKA_TOPIC", "telemetry-validated")  # or "telemetry-confirmation"

consumer = Consumer(
    {
        "bootstrap.servers": os.environ["KAFKA_BOOTSTRAP"],
        "security.protocol": "SASL_SSL",
        "sasl.mechanism": "PLAIN",
        "sasl.username": os.getenv("KAFKA_USERNAME", "brain"),
        "sasl.password": read_secret("KAFKA_PASSWORD_FILE"),
        "ssl.ca.location": os.environ["KAFKA_SSL_CA_LOCATION"],
        "group.id": os.getenv("KAFKA_GROUP_ID", "brain-processor"),
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    }
)

consumer.subscribe([topic])

try:
    while True:
        msg = consumer.poll(timeout=1.0)
        if msg is None:
            continue
        if msg.error():
            if msg.error().code() != KafkaError._PARTITION_EOF:
                print(f"Consumer error: {msg.error()}")
            continue

        payload = json.loads(msg.value().decode("utf-8"))
        print(
            f"[{msg.topic()}:{msg.partition()}@{msg.offset()}] "
            f"key={msg.key().decode('utf-8') if msg.key() else None} payload={payload}"
        )
        consumer.commit(message=msg, asynchronous=False)
finally:
    consumer.close()
```

#### Example Payloads Received by Brain

- From **`telemetry-validated`**:
  ```json
  {
    "sensor_id": "z1-wl1",
    "cluster_id": "water_level",
    "value": 3.25,
    "unit": "m",
    "timestamp": "2026-12-05T12:00:00Z",
    "reading_id": "r-z1-wl1-1",
    "status": "ok",
    "metadata": {
      "lat": 36.8,
      "lon": 10.18,
      "packet_order": 1,
      "type": "water_level",
      "lower_range": 0.0,
      "upper_range": 12.0,
      "zone_id": "zone-1"
    },
    "quality_flags": []
  }
  ```
- From **`telemetry-confirmation`**:
  ```json
  {
    "verdict_id": "v-123456",
    "reading_id": "r-z1-wl1-1",
    "device_id": "z1-wl1",
    "state": "TRUSTED",
    "trusted": true,
    "trust": 0.97,
    "reasons": [],
    "sig": "<base64-ed25519-signature>"
  }
  ```

---

## 4. ACL Matrix by Role

`KAFKA_ALLOW_EVERYONE_IF_NO_ACL_FOUND` is set to `false` (`StandardAuthorizer`). Any topic or consumer group operation not explicitly listed below is **denied**.

| Role (`User:<name>`) | Topic Permissions (`ALLOW`) | Consumer Group Permissions (`ALLOW`) | Purpose |
| :--- | :--- | :--- | :--- |
| **`broker`** | Superuser (`*`) | Superuser (`*`) | Internal inter-broker replication & KRaft controller auth |
| **`admin`** | Superuser (`*`) | Superuser (`*`) | Topic/ACL provisioning and Kafka UI inspection |
| **`twin`** | `telemetry-ingest`: `Write`, `Describe`<br>`telemetry-confirmation`: `Read`, `Describe` | `twin-processor` (`LITERAL`): `Read` | Layer 1 Twin publishes raw telemetry and reads signed trust confirmations |
| **`brain`** | `telemetry-validated`: `Read`, `Describe`<br>`telemetry-confirmation`: `Read`, `Describe` | `brain-processor` (`LITERAL`): `Read` | Layer 2 Brain consumes validated telemetry and Guardian verdicts |
| **`guardian`** | `telemetry-ingest`: `Read`, `Describe`<br>`devices-metadata`: `Read`, `Describe`<br>`telemetry-validated`: `Read`, `Write`, `Describe`<br>`telemetry-dlq`: `Write`, `Describe`<br>`telemetry-anomaly`: `Write`, `Describe`<br>`telemetry-confirmation`: `Write`, `Describe`<br>`model-verification`: `Write`, `Describe` | `guardian-processor` (`PREFIXED`): `Read`<br>`raw-ingestor` (`LITERAL`): `Read` | Layer 3 Flink pipelines (`guardian-processor-*`, `raw-ingestor`) and Guardian Orchestrator |
| **`action_taker`** | `telemetry-dlq`: `Read`, `Describe`<br>`telemetry-anomaly`: `Read`, `Describe` | `action-taker-processor` (`LITERAL`): `Read` | Read-only anomaly/DLQ consumer executing containment via Twin MCP |
| **`broadcast`** | `devices-metadata`: `Write`, `Describe` | — | Device metadata synchronizer populating the compacted metadata topic |

---

## 5. Active Topics Reference

| Topic | Partitions | Replication Factor | Retention / Cleanup | Producers | Consumers |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `telemetry-ingest` | 6 | 3 | 7 days / 1 GB per partition (`lz4`) | `twin` | `guardian` |
| `devices-metadata` | 3 | 3 | `compact` (`lz4`) | `broadcast` | `guardian` |
| `telemetry-validated` | 6 | 3 | 7 days / 1 GB per partition (`lz4`) | `guardian` | `guardian`, `brain` |
| `telemetry-dlq` | 3 | 3 | 30 days / 256 MB per partition (`lz4`) | `guardian` | `action_taker` |
| `telemetry-anomaly` | 3 | 3 | 7 days / 256 MB per partition (`lz4`) | `guardian` | `action_taker` |
| `telemetry-confirmation` | 6 | 3 | 7 days / 128 MB per partition (`lz4`) | `guardian` | `brain`, `twin` |
| `model-verification` | 6 | 3 | 7 days / 256 MB per partition (`lz4`) | `guardian` | Downstream model step |

*(Note: `guardian-processor` uses a `PREFIXED` ACL so all Flink/Orchestrator groups starting with `guardian-processor` — `guardian-processor`, `guardian-processor-raw`, `guardian-processor-metadata`, `guardian-processor-static-check` — are authorized.)*
