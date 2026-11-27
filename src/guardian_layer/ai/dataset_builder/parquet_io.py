"""Deterministic Parquet bytes + SHA-256 (#140)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq

from guardian_layer.ai.dataset_builder.split import SplitRow


@dataclass(frozen=True, slots=True)
class ParquetArtifact:
    data: bytes
    content_hash: str  # full sha256 hex
    hash_prefix: str  # first 8 chars


def rows_to_parquet(rows: list[SplitRow], feature_keys: list[str]) -> ParquetArtifact:
    """Stable column order and row order → same inputs give the same hash."""
    ordered = sorted(
        rows,
        key=lambda r: (r.labeled.window.window_end, r.labeled.window.id),
    )
    columns: dict[str, list[object]] = {
        "id": [],
        "sensor_id": [],
        "window_start": [],
        "window_end": [],
        "score": [],
        "label": [],
        "split": [],
        "model_name": [],
        "model_version": [],
    }
    for key in feature_keys:
        columns[f"feat_{key}"] = []

    for row in ordered:
        w = row.labeled.window
        columns["id"].append(w.id)
        columns["sensor_id"].append(w.sensor_id)
        columns["window_start"].append(w.window_start.isoformat())
        columns["window_end"].append(w.window_end.isoformat())
        columns["score"].append(row.labeled.score)
        columns["label"].append(row.labeled.label)
        columns["split"].append(row.split)
        columns["model_name"].append(row.labeled.model_name)
        columns["model_version"].append(row.labeled.model_version)
        for key in feature_keys:
            columns[f"feat_{key}"].append(float(w.features[key]))

    table = pa.table(columns)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="snappy")
    data = sink.getvalue().to_pybytes()
    digest = hashlib.sha256(data).hexdigest()
    return ParquetArtifact(data=data, content_hash=digest, hash_prefix=digest[:8])
