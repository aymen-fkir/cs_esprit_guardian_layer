"""Short-window feature extraction and sensor metadata summarization."""

from __future__ import annotations

from datetime import UTC
from typing import Any

import numpy as np

from guardian_layer.models.processing import ModelMeta
from guardian_layer.models.sensor import Sensor
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess

from ..schema import FeatureBatch


def extract_sensor_metadata(
    preprocessor: PreProcess,
    readings: list[Sensor],
    *,
    window_seconds: float,
) -> dict[str, Any]:
    """Summarize sensor & window metadata from one sensor's deduplicated readings."""
    ordered = sorted(readings, key=preprocessor.series_key)
    first, last = ordered[0], ordered[-1]
    meta_obj = next((r.metadata for r in ordered if r.metadata is not None), None)
    quality_flags = list(
        dict.fromkeys(flag.value for r in ordered for flag in r.quality_flags)
    )
    first_ts = (
        first.timestamp.astimezone(UTC)
        if first.timestamp.tzinfo is not None
        else first.timestamp.replace(tzinfo=UTC)
    )
    last_ts = (
        last.timestamp.astimezone(UTC)
        if last.timestamp.tzinfo is not None
        else last.timestamp.replace(tzinfo=UTC)
    )
    return {
        "cluster_id": first.cluster_id,
        "unit": first.unit,
        "sample_count": len(ordered),
        "window_seconds": window_seconds,
        "first_timestamp": first_ts.isoformat(),
        "last_timestamp": last_ts.isoformat(),
        "first_reading_id": first.reading_id,
        "last_reading_id": last.reading_id,
        "status": last.status,
        "quality_flags": quality_flags,
        "sensor_type": meta_obj.type if meta_obj is not None else None,
        "lat": meta_obj.lat if meta_obj is not None else None,
        "lon": meta_obj.lon if meta_obj is not None else None,
        "lower_range": meta_obj.lower_range if meta_obj is not None else None,
        "upper_range": meta_obj.upper_range if meta_obj is not None else None,
        "zone_id": meta_obj.zone_id if meta_obj is not None else None,
    }


def build_short_window_batch(
    preprocessor: PreProcess,
    decompose: Decompose,
    meta: ModelMeta,
    readings: list[Sensor],
    *,
    window_seconds: float,
    min_rate: float,
    confirmation_reading_ids: set[str] | None = None,
) -> FeatureBatch:
    """Transform one 20 s window of readings into a batched FP32 feature matrix.

    Matches ``process_window`` + ``AnomalyDetector.is_short`` column-for-column:
    sensors with ``sample_count / window_seconds < min_rate`` are skipped.
    """
    raw_by_sensor: dict[str, list[Sensor]] = {}
    for reading in readings:
        raw_by_sensor.setdefault(reading.sensor_id, []).append(reading)

    unique, counters = preprocessor.deduplicate(preprocessor.finite(readings))
    by_sensor: dict[str, list[Sensor]] = {}
    for reading in unique:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)

    fast_only_keys = set(preprocessor.settings.counter_keys) | set(
        preprocessor.short_keys()
    )
    needs_full = bool(set(meta.keys) - fast_only_keys)

    by_cluster: dict[str, list[Sensor]] = {}
    if needs_full:
        for reading in unique:
            by_cluster.setdefault(preprocessor.cluster_key(reading), []).append(reading)

    sensor_ids: list[str] = []
    sample_counts: list[float] = []
    sensor_metadata: list[dict[str, Any]] = []
    rows_by_sensor: dict[str, dict[str, float]] = {}
    summaries = []
    skipped_slow = 0

    for sensor_id, own in by_sensor.items():
        count = float(len(own))
        if count / window_seconds < min_rate:
            skipped_slow += 1
            if not needs_full:
                continue
        times, raw = preprocessor.sensor_series(own)
        row: dict[str, float] = {
            **counters[sensor_id],
            **preprocessor.short_features(decompose, times, raw),
        }
        if needs_full:
            cluster = preprocessor.cluster_key(own[0])
            value_range = preprocessor.find_range(own, by_cluster[cluster])
            normalized = preprocessor.normalize(raw, value_range)
            row.update(
                preprocessor.value_features(times, normalized, value_range is not None)
            )
            row.update(
                decompose.caller(meta.method, preprocessor.resample(times, normalized))
            )
            summaries.append(
                preprocessor.sensor_summary(sensor_id, own, normalized, cluster)
            )
        if count / window_seconds >= min_rate:
            sensor_ids.append(sensor_id)
            sample_counts.append(count)
            meta_entry = extract_sensor_metadata(
                preprocessor, own, window_seconds=window_seconds
            )
            meta_entry["confirmation_reading_ids"] = list(
                dict.fromkeys(
                    r.reading_id
                    for r in raw_by_sensor.get(sensor_id, own)
                    if r.reading_id
                    and (
                        confirmation_reading_ids is None
                        or r.reading_id in confirmation_reading_ids
                    )
                )
            )
            sensor_metadata.append(meta_entry)
            rows_by_sensor[sensor_id] = row

    if needs_full and summaries:
        for sensor_id, spatial in preprocessor.spatial_features(summaries).items():
            if sensor_id in rows_by_sensor:
                rows_by_sensor[sensor_id].update(spatial)

    if not sensor_ids:
        empty = np.empty((0, len(meta.keys)), dtype=np.float32)
        return FeatureBatch((), (), (), empty, skipped_slow)

    matrix = np.ascontiguousarray(
        [[rows_by_sensor[sid][key] for key in meta.keys] for sid in sensor_ids],
        dtype=np.float32,
    )
    return FeatureBatch(
        sensor_ids=tuple(sensor_ids),
        sample_counts=tuple(sample_counts),
        sensor_metadata=tuple(sensor_metadata),
        matrix=matrix,
        skipped_slow=skipped_slow,
    )
