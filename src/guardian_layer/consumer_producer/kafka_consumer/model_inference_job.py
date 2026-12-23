"""Model-inference job (Async I/O + gRPC to Triton).

model-verification (plain Sensor JSON from static-check-pipeline) ->
20 s processing-time windows keyed by cluster_id (FeatureBatchWindow) ->
short-window feature extraction -> Async I/O + gRPC inference on Triton
(TritonAsyncInference via AsyncDataStream.unordered_wait) ->
anomalies (keyed by device_id) to telemetry-anomaly, invalid records to
telemetry-dlq.
"""

import os

from pyflink.common import Row, Time, Types, WatermarkStrategy
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream import DataStream, StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import (
    KafkaOffsetResetStrategy,
    KafkaOffsetsInitializer,
    KafkaSource,
)
from pyflink.table import StreamTableEnvironment

from guardian_layer.consumer_producer.kafka_consumer.jobs.model_inference import (
    BATCH_RECORD_TYPE,
    DEFAULT_TRITON_GRPC_TARGET,
    INFERENCE_OUTCOME_TYPE,
    PREWINDOWED_BATCH,
    DirectFeatureBatch,
    FeatureBatchWindow,
    ParseVerificationInput,
    RouteInferenceOutcome,
    TritonAsyncInference,
    TritonAsyncProcessAdapter,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    PARSED_SENSOR_TYPE,
    env_flag,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.async_compat import (
    HAS_ASYNC_DATA_STREAM,
    AsyncDataStream,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.confirmation import (
    CONFIRMATION,
    CONFIRMATION_TOPIC,
    EncryptKeyedJwe,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import REJECTED
from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    BOOTSTRAP,
    DLQ_TOPIC,
    KEYED_RECORD_TYPE,
    add_keyed_kafka_sink,
    get_kafka_properties,
)


def _optional_float(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else None


def _optional_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else None


def _optional_str(name: str) -> str | None:
    raw = os.getenv(name, "").strip()
    return raw or None


ENVIRONMENT = os.getenv("ENVIRONMENT", "prod").strip().lower()
JWE_ENCRYPT_OUTPUT = env_flag("JWE_ENCRYPT_OUTPUT", default=True)
JWE_OUTPUT_PEER = os.getenv("JWE_OUTPUT_PEER", "guardian").strip().lower()
JWE_ENCRYPT_CONFIRMATION = env_flag(
    "JWE_ENCRYPT_CONFIRMATION",
    default=JWE_ENCRYPT_OUTPUT,
)
CONFIRMATION_JWE_PEER = os.getenv("CONFIRMATION_JWE_PEER", "twin").strip().lower()
VERIFICATION_TOPIC = os.getenv("KAFKA_VERIFICATION_TOPIC", "model-verification")
ANOMALY_TOPIC = os.getenv("KAFKA_ANOMALY_TOPIC", "telemetry-anomaly")
# Under the `guardian-processor` prefix so the existing PREFIXED Kafka ACL applies
GROUP_ID = os.getenv("MODEL_INFERENCE_GROUP_ID", "guardian-processor-model-inference")
PARALLELISM = int(os.getenv("MODEL_INFERENCE_PARALLELISM", "3"))
WINDOW_SECONDS = int(os.getenv("MODEL_INFERENCE_WINDOW_SECONDS", "20"))
SLIDE_SECONDS = int(os.getenv("MODEL_INFERENCE_SLIDE_SECONDS", "5"))
TRITON_GRPC_URL = _optional_str("TRITON_GRPC_URL") or DEFAULT_TRITON_GRPC_TARGET
TRITON_MODEL_NAME = os.getenv("TRITON_MODEL_NAME", "short_window")
TRITON_MODEL_VERSION = _optional_str("TRITON_MODEL_VERSION")
MODEL_MLFLOW_RUN_ID = _optional_str("MODEL_MLFLOW_RUN_ID") or _optional_str(
    "MLFLOW_RUN_ID"
)
TRITON_MAX_BATCH_SIZE = _optional_int("TRITON_MAX_BATCH_SIZE")
TRITON_REQUEST_TIMEOUT_S = _optional_float("TRITON_REQUEST_TIMEOUT_S")
TRITON_RETRIES = _optional_int("TRITON_RETRIES")
TRITON_BACKOFF_S = _optional_float("TRITON_BACKOFF_S")
ASYNC_CAPACITY = int(os.getenv("MODEL_INFERENCE_ASYNC_CAPACITY", "100"))
ASYNC_TIMEOUT_S = float(os.getenv("MODEL_INFERENCE_ASYNC_TIMEOUT_S", "60.0"))
MODEL_META_PATH = _optional_str("MODEL_META_PATH")
THRESHOLD_OVERRIDE = _optional_float("MODEL_INFERENCE_THRESHOLD")
MIN_RATE_OVERRIDE = _optional_float("MODEL_INFERENCE_MIN_RATE")
TRANSFORM_DATABASE_URL = _optional_str("TRANSFORM_DATABASE_URL") or _optional_str(
    "GUARDIAN_DATABASE_URL"
)
INFERENCE_DATABASE_URL = _optional_str("INFERENCE_DATABASE_URL") or _optional_str(
    "GUARDIAN_DATABASE_URL"
)
DB_RETRIES = int(os.getenv("SUPABASE_SINK_RETRIES", "3"))
DB_BACKOFF_S = float(os.getenv("SUPABASE_SINK_BACKOFF_S", "0.5"))


def verification_source() -> KafkaSource:
    builder = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(VERIFICATION_TOPIC)
        .set_group_id(GROUP_ID)
        # LATEST on first start only: windows are in processing time, so old
        # retained history would otherwise be batched as if it just arrived
        .set_starting_offsets(
            KafkaOffsetsInitializer.committed_offsets(KafkaOffsetResetStrategy.LATEST)
        )
        .set_value_only_deserializer(SimpleStringSchema())
    )
    for key, value in get_kafka_properties().items():
        builder.set_property(key, value)
    return builder.build()


def attach_async_inference(
    batches: DataStream,
    async_fn: TritonAsyncInference,
    *,
    timeout_s: float = ASYNC_TIMEOUT_S,
    capacity: int = ASYNC_CAPACITY,
) -> DataStream:
    """Attach Triton gRPC inference using PyFlink Async I/O when available."""
    if HAS_ASYNC_DATA_STREAM and AsyncDataStream is not None:
        return AsyncDataStream.unordered_wait(
            data_stream=batches,
            async_function=async_fn,
            timeout=Time.milliseconds(int(timeout_s * 1000)),
            capacity=capacity,
            output_type=INFERENCE_OUTCOME_TYPE,
        )
    return batches.process(
        TritonAsyncProcessAdapter(async_fn, timeout_s=timeout_s),
        output_type=INFERENCE_OUTCOME_TYPE,
    )


def main():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(PARALLELISM)
    env.enable_checkpointing(30_000)

    table_env = StreamTableEnvironment.create(env)
    table_env.get_config().set("pipeline.name", "model-inference-pipeline")

    raw = env.from_source(
        source=verification_source(),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="model-verification",
    )

    # Invalid records leave here so key_by and windowing cannot fail on bad JSON.
    # Pre-windowed batches from static-check-pipeline take PREWINDOWED_BATCH for
    # immediate feature extraction (no second 20 s wait); individual Sensor JSONs
    # fall back to the sliding FeatureBatchWindow.
    parsed = raw.process(ParseVerificationInput(), output_type=PARSED_SENSOR_TYPE)
    parse_rejected = parsed.get_side_output(REJECTED)

    direct_batches = parsed.get_side_output(PREWINDOWED_BATCH).process(
        DirectFeatureBatch(
            WINDOW_SECONDS,
            model_name=TRITON_MODEL_NAME,
            meta_path=MODEL_META_PATH,
            min_rate=MIN_RATE_OVERRIDE,
        ),
        output_type=BATCH_RECORD_TYPE,
    )

    windowed_batches = parsed.key_by(
        lambda row: row[0],
        key_type=Types.STRING(),
    ).process(
        FeatureBatchWindow(
            WINDOW_SECONDS,
            slide_seconds=SLIDE_SECONDS,
            model_name=TRITON_MODEL_NAME,
            meta_path=MODEL_META_PATH,
            min_rate=MIN_RATE_OVERRIDE,
        ),
        output_type=BATCH_RECORD_TYPE,
    )

    batches = direct_batches.union(windowed_batches)

    outcomes = attach_async_inference(
        batches,
        TritonAsyncInference(
            triton_grpc_url=TRITON_GRPC_URL,
            model_name=TRITON_MODEL_NAME,
            model_version_fallback=TRITON_MODEL_VERSION,
            mlflow_run_id=MODEL_MLFLOW_RUN_ID,
            window_seconds=WINDOW_SECONDS,
            meta_path=MODEL_META_PATH,
            threshold_override=THRESHOLD_OVERRIDE,
            max_batch_size=TRITON_MAX_BATCH_SIZE,
            request_timeout_s=TRITON_REQUEST_TIMEOUT_S,
            retries=TRITON_RETRIES,
            backoff_s=TRITON_BACKOFF_S,
            transform_database_url=TRANSFORM_DATABASE_URL,
            inference_database_url=INFERENCE_DATABASE_URL,
            db_retries=DB_RETRIES,
            db_backoff_s=DB_BACKOFF_S,
        ),
        timeout_s=ASYNC_TIMEOUT_S,
        capacity=ASYNC_CAPACITY,
    )

    anomalies = outcomes.process(
        RouteInferenceOutcome(),
        output_type=KEYED_RECORD_TYPE,
    )
    rejected = parse_rejected.union(anomalies.get_side_output(REJECTED))

    confirmations = (
        anomalies.get_side_output(CONFIRMATION)
        .union(direct_batches.get_side_output(CONFIRMATION))
        .union(windowed_batches.get_side_output(CONFIRMATION))
    )
    if ENVIRONMENT == "prod" and JWE_ENCRYPT_CONFIRMATION:
        outbound_confirmations = confirmations.process(
            EncryptKeyedJwe(
                peer=CONFIRMATION_JWE_PEER,
                environment=ENVIRONMENT,
                encrypt_enabled=JWE_ENCRYPT_CONFIRMATION,
            ),
            output_type=KEYED_RECORD_TYPE,
        )
    else:
        outbound_confirmations = confirmations

    dlq = rejected.map(
        lambda body: Row(None, body),
        output_type=KEYED_RECORD_TYPE,
    )
    if ENVIRONMENT == "prod" and JWE_ENCRYPT_OUTPUT:
        outbound_anomalies = anomalies.process(
            EncryptKeyedJwe(
                peer=JWE_OUTPUT_PEER,
                environment=ENVIRONMENT,
                encrypt_enabled=JWE_ENCRYPT_OUTPUT,
            ),
            output_type=KEYED_RECORD_TYPE,
        )
        outbound_dlq = dlq.process(
            EncryptKeyedJwe(
                peer=JWE_OUTPUT_PEER,
                environment=ENVIRONMENT,
                encrypt_enabled=JWE_ENCRYPT_OUTPUT,
            ),
            output_type=KEYED_RECORD_TYPE,
        )
    else:
        outbound_anomalies = anomalies
        outbound_dlq = dlq

    statement_set = table_env.create_statement_set()
    add_keyed_kafka_sink(table_env, statement_set, outbound_anomalies, ANOMALY_TOPIC)
    add_keyed_kafka_sink(
        table_env, statement_set, outbound_confirmations, CONFIRMATION_TOPIC
    )
    add_keyed_kafka_sink(table_env, statement_set, outbound_dlq, DLQ_TOPIC)
    statement_set.execute()


if __name__ == "__main__":
    main()
