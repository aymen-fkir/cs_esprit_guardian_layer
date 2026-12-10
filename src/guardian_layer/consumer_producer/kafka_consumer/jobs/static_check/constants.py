"""Constants, Flink Row types, and output tags for the static-check job."""

from __future__ import annotations

from pyflink.common import Types
from pyflink.datastream.output_tag import OutputTag

from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    KEYED_RECORD_TYPE,
)

# (cluster_id, sensor_id, reading_id, raw_sensor_json): parsed once in ParseSensor so
# key_by and StaticCheckWindow.process_element do not re-parse every message.
PARSED_SENSOR_TYPE = Types.ROW_NAMED(
    ["cluster_id", "sensor_id", "reading_id", "payload"],
    [Types.STRING(), Types.STRING(), Types.STRING(), Types.STRING()],
)
ANOMALY = OutputTag("anomaly", KEYED_RECORD_TYPE)

TRUSTED = {"trusted": True}

# Schema tag for pre-windowed cluster batches emitted to model-verification so
# model-inference-pipeline scores them immediately without re-windowing.
WINDOW_BATCH_SCHEMA = "window_batch_v1"
