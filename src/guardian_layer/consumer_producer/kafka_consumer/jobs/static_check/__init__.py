"""Operators and helpers of the static-check job (#164).

StaticCheck on 20 s processing-time windows, keyed by cluster_id so spoofed_data
sees every neighbour. Window readings and liveness counters are Flink keyed state,
so they are checkpointed.
"""

from .constants import ANOMALY, PARSED_SENSOR_TYPE, TRUSTED
from .helpers import anomaly_record, check_window, env_flag, validated_source
from .operators import ParseSensor, StaticCheckWindow

__all__ = [
    "ANOMALY",
    "PARSED_SENSOR_TYPE",
    "ParseSensor",
    "StaticCheckWindow",
    "TRUSTED",
    "anomaly_record",
    "check_window",
    "env_flag",
    "validated_source",
]
