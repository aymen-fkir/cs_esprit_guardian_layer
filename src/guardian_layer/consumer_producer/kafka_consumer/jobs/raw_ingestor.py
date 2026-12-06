import json
import logging
import os
import time
from collections.abc import Iterator

from influxdb_client.client.influxdb_client import InfluxDBClient
from influxdb_client.client.write.point import Point
from influxdb_client.client.write_api import SYNCHRONOUS
from influxdb_client.domain.write_precision import WritePrecision
from influxdb_client.rest import ApiException
from pydantic import ValidationError
from pyflink.common import Types
from pyflink.datastream.functions import ProcessFunction
from pyflink.datastream.output_tag import OutputTag
from urllib3.exceptions import HTTPError

from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import (
    DecryptJwe,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import (
    REJECTED,
    reject,
)
from guardian_layer.models.sensor import Sensor

logger = logging.getLogger(__name__)


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes")


class ValidateValidatedReading(ProcessFunction):
    """Validate plain ``Sensor`` JSON records from ``telemetry-validated``."""

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as exc:
            yield REJECTED, reject("E100_DESERIALIZE", str(exc), value)
            return

        if not isinstance(payload, dict):
            yield (
                REJECTED,
                reject("E100_DESERIALIZE", "payload is not an object", value),
            )
            return

        try:
            sensor = Sensor.model_validate(payload)
        except ValidationError as exc:
            yield REJECTED, reject("E300_SCHEMA", exc.json(), payload)
            return
        except ValueError as exc:
            yield REJECTED, reject("E300_SCHEMA", str(exc), payload)
            return

        yield sensor.model_dump_json()


def reading_to_point(sensor: Sensor) -> Point:
    """Map a validated ``Sensor`` deterministically to an InfluxDB ``Point``."""
    point = (
        Point("sensor_reading")
        .tag("sensor_id", sensor.sensor_id)
        .tag("cluster_id", sensor.cluster_id)
        .field("value", float(sensor.value))
        .field("unit", sensor.unit)
        .time(sensor.timestamp, WritePrecision.US)
    )
    if sensor.reading_id:
        point.tag("reading_id", sensor.reading_id)
    if sensor.status is not None:
        point.field("status", sensor.status)
    if sensor.quality_flags:
        point.field(
            "quality_flags",
            ",".join(flag.value for flag in sensor.quality_flags),
        )
    if sensor.metadata is not None:
        point.tag("sensor_type", sensor.metadata.type)
        if sensor.metadata.zone_id:
            point.tag("zone_id", sensor.metadata.zone_id)
        point.field("packet_order", sensor.metadata.packet_order)
        if sensor.metadata.lat is not None:
            point.field("lat", float(sensor.metadata.lat))
        if sensor.metadata.lon is not None:
            point.field("lon", float(sensor.metadata.lon))
        if sensor.metadata.lower_range is not None:
            point.field("lower_range", float(sensor.metadata.lower_range))
        if sensor.metadata.upper_range is not None:
            point.field("upper_range", float(sensor.metadata.upper_range))
    return point


class InfluxDBWriter(ProcessFunction):
    """Write validated ``Sensor`` JSON points to InfluxDB with exponential backoff."""

    def __init__(
        self,
        url: str | None = None,
        org: str | None = None,
        bucket: str | None = None,
        token_file: str | None = None,
        max_attempts: int | None = None,
        initial_backoff_seconds: float | None = None,
        max_backoff_seconds: float | None = None,
    ):
        super().__init__()
        self._url = url
        self._org = org
        self._bucket = bucket
        self._token_file = token_file
        self._max_attempts = max_attempts
        self._initial_backoff_seconds = initial_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        if self._max_attempts is not None and self._max_attempts < 1:
            raise ValueError("INFLUXDB_MAX_ATTEMPTS must be at least 1")

    def open(self, runtime_context):
        self._resolved_url = self._url or os.getenv(
            "INFLUXDB_URL", "http://influxdb:8086"
        )
        self._resolved_org = self._org or os.getenv("INFLUXDB_ORG", "guardian")
        self._resolved_bucket = self._bucket or os.getenv(
            "INFLUXDB_BUCKET", "telemetry"
        )
        resolved_token_file = self._token_file or os.getenv(
            "INFLUXDB_TOKEN_FILE", "/run/secrets/influxdb_token"
        )
        self._resolved_max_attempts = (
            self._max_attempts
            if self._max_attempts is not None
            else int(os.getenv("INFLUXDB_MAX_ATTEMPTS", "5"))
        )
        self._resolved_initial_backoff_seconds = (
            self._initial_backoff_seconds
            if self._initial_backoff_seconds is not None
            else float(os.getenv("INFLUXDB_INITIAL_BACKOFF_SECONDS", "1"))
        )
        self._resolved_max_backoff_seconds = (
            self._max_backoff_seconds
            if self._max_backoff_seconds is not None
            else float(os.getenv("INFLUXDB_MAX_BACKOFF_SECONDS", "30"))
        )
        if self._resolved_max_attempts < 1:
            raise ValueError("INFLUXDB_MAX_ATTEMPTS must be at least 1")

        try:
            with open(resolved_token_file, encoding="utf-8") as token_file:
                token = token_file.read().strip()
        except OSError as exc:
            raise RuntimeError(
                f"Failed to read InfluxDB token from {resolved_token_file}: {exc}"
            ) from exc
        if not token:
            raise RuntimeError(f"InfluxDB token file is empty: {resolved_token_file}")

        self._client = InfluxDBClient(
            url=self._resolved_url, token=token, org=self._resolved_org
        )
        self._write_api = self._client.write_api(write_options=SYNCHRONOUS)

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[str]:
        point = reading_to_point(
            Sensor.model_validate_json(value, context={"trusted": True})
        )
        for attempt in range(self._resolved_max_attempts):
            try:
                self._write_api.write(
                    self._resolved_bucket, self._resolved_org, record=point
                )
                return iter(())
            except ApiException as exc:
                retryable = exc.status in (408, 425, 429) or (
                    exc.status is not None and 500 <= exc.status < 600
                )
                if not retryable or attempt + 1 == self._resolved_max_attempts:
                    raise
                self._wait_before_retry(attempt, exc)
            except HTTPError as exc:
                if attempt + 1 == self._resolved_max_attempts:
                    raise
                self._wait_before_retry(attempt, exc)
        return iter(())

    def _wait_before_retry(self, attempt: int, error: Exception) -> None:
        delay = min(
            self._resolved_initial_backoff_seconds * (2**attempt),
            self._resolved_max_backoff_seconds,
        )
        logger.warning(
            "InfluxDB write failed; retrying attempt %s/%s in %.1f seconds: %s",
            attempt + 2,
            self._resolved_max_attempts,
            delay,
            error,
        )
        time.sleep(delay)

    def close(self):
        if hasattr(self, "_client"):
            self._client.close()


def _discarding_sink():
    from pyflink.datastream.connectors import Sink

    return Sink("org.apache.flink.streaming.api.functions.sink.v2.DiscardingSink")


def _validated_source():
    from pyflink.common.serialization import SimpleStringSchema
    from pyflink.datastream.connectors.kafka import (
        KafkaOffsetResetStrategy,
        KafkaOffsetsInitializer,
        KafkaSource,
    )

    from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
        BOOTSTRAP,
        VALIDATED_TOPIC,
        get_kafka_properties,
    )

    builder = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(os.getenv("RAW_INGESTOR_INPUT_TOPIC", VALIDATED_TOPIC))
        .set_group_id(os.getenv("KAFKA_GROUP_ID", "raw-ingestor"))
        .set_starting_offsets(
            KafkaOffsetsInitializer.committed_offsets(KafkaOffsetResetStrategy.EARLIEST)
        )
        .set_value_only_deserializer(SimpleStringSchema())
    )
    for key, value in get_kafka_properties().items():
        builder.set_property(key, value)
    return builder.build()


def build_pipeline(
    flink,
    stream,
    *,
    dlq_sink=None,
    writer: InfluxDBWriter | None = None,
    environment: str | None = None,
    jwe_decrypt: bool = False,
    jwe_peer: str = "guardian",
    vault_secrets_dir: str | None = None,
):
    """Attach optional JWE decryption, validation, InfluxDB writing, and DLQ routing."""
    rejected_streams = []
    resolved_env = (
        (environment if environment is not None else os.getenv("ENVIRONMENT", "prod"))
        .strip()
        .lower()
    )
    if resolved_env == "prod" and jwe_decrypt:
        decrypted = stream.process(
            DecryptJwe(
                vault_secrets_dir=vault_secrets_dir,
                peer=jwe_peer,
                environment=resolved_env,
                decrypt_enabled=True,
            ),
            output_type=Types.STRING(),
        )
        rejected_streams.append(decrypted.get_side_output(REJECTED))
    else:
        decrypted = stream

    valid = decrypted.process(ValidateValidatedReading(), output_type=Types.STRING())
    rejected_streams.append(valid.get_side_output(REJECTED))
    rejected = (
        rejected_streams[0].union(*rejected_streams[1:])
        if len(rejected_streams) > 1
        else rejected_streams[0]
    )

    written = valid.process(writer or InfluxDBWriter(), output_type=Types.STRING())
    written.sink_to(_discarding_sink())
    if dlq_sink is not None:
        rejected.sink_to(dlq_sink)
    else:
        rejected.sink_to(_discarding_sink())


def main():
    from pyflink.common import WatermarkStrategy
    from pyflink.datastream import StreamExecutionEnvironment

    from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
        DLQ_TOPIC,
        kafka_sink,
    )

    parallelism = int(os.getenv("PARALLELISM", "6"))
    environment = os.getenv("ENVIRONMENT", "prod").strip().lower()
    jwe_decrypt = _env_flag("JWE_DECRYPT", default=True)
    jwe_peer = os.getenv("JWE_PEER", "guardian").strip().lower()

    flink = StreamExecutionEnvironment.get_execution_environment()
    flink.set_parallelism(parallelism)
    flink.enable_checkpointing(30_000)

    validated = flink.from_source(
        source=_validated_source(),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="telemetry-validated-ingestor",
    )
    build_pipeline(
        flink,
        validated,
        dlq_sink=kafka_sink(DLQ_TOPIC),
        environment=environment,
        jwe_decrypt=jwe_decrypt,
        jwe_peer=jwe_peer,
    )
    flink.execute("guardian-processor-raw-ingestor")
