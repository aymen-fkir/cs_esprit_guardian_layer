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
from pyflink.datastream.functions import ProcessFunction, SinkFunction
from pyflink.datastream.output_tag import OutputTag
from urllib3.exceptions import HTTPError

from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import (
    REJECTED,
    DecryptJwe,
    reject,
)
from guardian_layer.models.telemetry import TwinSensorReading

logger = logging.getLogger(__name__)


class ValidateRawReading(ProcessFunction):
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
            reading = TwinSensorReading.model_validate(payload)
        except ValidationError as exc:
            yield REJECTED, reject("E300_SCHEMA", exc.json(), payload)
            return

        yield reading.model_dump_json()


class NormalizeJweRejection(ProcessFunction):
    _CODES = {
        "E150_NOT_JWE": "E200_JWE_FORMAT",
        "E151_JWE_DECRYPT_FAILED": "E200_JWE_DECRYPT_FAILED",
    }

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[str]:
        rejection = json.loads(value)
        rejection["error_code"] = self._CODES.get(
            rejection.get("error_code"), rejection.get("error_code")
        )
        yield json.dumps(rejection)


def reading_to_point(reading: TwinSensorReading) -> Point:
    point = (
        Point("twin_sensor_reading")
        .tag("device_id", reading.device_id)
        .tag("device_type", reading.device_type)
        .tag("reading_id", reading.reading_id)
        .field("value", float(reading.value))
        .field("unit", reading.unit)
        .field("seq", reading.seq)
        .time(reading.ts, WritePrecision.US)
    )
    if reading.status is not None:
        point.field("status", reading.status)
    if reading.location is not None:
        location = (
            json.dumps(reading.location, sort_keys=True, separators=(",", ":"))
            if isinstance(reading.location, dict)
            else reading.location
        )
        point.field("location", location)
    return point


class InfluxDBSink(SinkFunction):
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
        self._url = url or os.getenv("INFLUXDB_URL", "http://influxdb:8086")
        self._org = org or os.getenv("INFLUXDB_ORG", "guardian")
        self._bucket = bucket or os.getenv("INFLUXDB_BUCKET", "telemetry")
        self._token_file = token_file or os.getenv(
            "INFLUXDB_TOKEN_FILE", "/run/secrets/influxdb_token"
        )
        self._max_attempts = (
            max_attempts
            if max_attempts is not None
            else int(os.getenv("INFLUXDB_MAX_ATTEMPTS", "5"))
        )
        self._initial_backoff_seconds = (
            initial_backoff_seconds
            if initial_backoff_seconds is not None
            else float(os.getenv("INFLUXDB_INITIAL_BACKOFF_SECONDS", "1"))
        )
        self._max_backoff_seconds = (
            max_backoff_seconds
            if max_backoff_seconds is not None
            else float(os.getenv("INFLUXDB_MAX_BACKOFF_SECONDS", "30"))
        )
        if self._max_attempts < 1:
            raise ValueError("INFLUXDB_MAX_ATTEMPTS must be at least 1")

    def open(self, runtime_context):
        try:
            with open(self._token_file, encoding="utf-8") as token_file:
                token = token_file.read().strip()
        except OSError as exc:
            raise RuntimeError(
                f"Failed to read InfluxDB token from {self._token_file}: {exc}"
            ) from exc
        if not token:
            raise RuntimeError(f"InfluxDB token file is empty: {self._token_file}")

        self._client = InfluxDBClient(url=self._url, token=token, org=self._org)
        self._write_api = self._client.write_api(write_options=SYNCHRONOUS)

    def invoke(self, value: str, context):
        point = reading_to_point(TwinSensorReading.model_validate_json(value))
        for attempt in range(self._max_attempts):
            try:
                self._write_api.write(self._bucket, self._org, record=point)
                return
            except ApiException as exc:
                retryable = exc.status in (408, 425, 429) or (
                    exc.status is not None and 500 <= exc.status < 600
                )
                if not retryable or attempt + 1 == self._max_attempts:
                    raise
                self._wait_before_retry(attempt, exc)
            except HTTPError as exc:
                if attempt + 1 == self._max_attempts:
                    raise
                self._wait_before_retry(attempt, exc)

    def _wait_before_retry(self, attempt: int, error: Exception) -> None:
        delay = min(
            self._initial_backoff_seconds * (2**attempt),
            self._max_backoff_seconds,
        )
        logger.warning(
            "InfluxDB write failed; retrying attempt %s/%s in %.1f seconds: %s",
            attempt + 2,
            self._max_attempts,
            delay,
            error,
        )
        time.sleep(delay)

    def close(self):
        if hasattr(self, "_client"):
            self._client.close()


def _raw_source():
    from pyflink.common.serialization import SimpleStringSchema
    from pyflink.datastream.connectors.kafka import (
        KafkaOffsetResetStrategy,
        KafkaOffsetsInitializer,
        KafkaSource,
    )

    from guardian_layer.consumer_producer.kafka_consumer.job import (
        BOOTSTRAP,
        get_kafka_properties,
    )

    builder = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(os.getenv("KAFKA_INPUT_TOPIC", "telemetry-ingest"))
        .set_group_id(os.getenv("KAFKA_GROUP_ID", "raw-ingestor"))
        .set_starting_offsets(
            KafkaOffsetsInitializer.committed_offsets(KafkaOffsetResetStrategy.EARLIEST)
        )
        .set_value_only_deserializer(SimpleStringSchema())
    )
    for key, value in get_kafka_properties().items():
        builder.set_property(key, value)
    return builder.build()


def main():
    from pyflink.common import WatermarkStrategy
    from pyflink.datastream import StreamExecutionEnvironment

    from guardian_layer.consumer_producer.kafka_consumer.job import (
        DLQ_TOPIC,
        JWE_DECRYPT,
        kafka_sink,
    )

    parallelism = int(os.getenv("PARALLELISM", "6"))
    environment = os.getenv("ENVIRONMENT", "prod").strip().lower()
    flink = StreamExecutionEnvironment.get_execution_environment()
    flink.set_parallelism(parallelism)
    flink.enable_checkpointing(30_000)

    raw = flink.from_source(
        source=_raw_source(),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="telemetry-raw-ingestor",
    )
    rejected_streams = []
    if environment == "prod" and JWE_DECRYPT:
        decrypted = raw.process(DecryptJwe(), output_type=Types.STRING())
        jwe_rejected = decrypted.get_side_output(REJECTED).process(
            NormalizeJweRejection(), output_type=Types.STRING()
        )
        rejected_streams.append(jwe_rejected)
    else:
        decrypted = raw

    valid = decrypted.process(ValidateRawReading(), output_type=Types.STRING())
    rejected_streams.append(valid.get_side_output(REJECTED))
    valid.add_sink(InfluxDBSink())
    rejected_streams[0].union(*rejected_streams[1:]).sink_to(kafka_sink(DLQ_TOPIC))
    flink.execute("guardian-processor-raw-ingestor")
