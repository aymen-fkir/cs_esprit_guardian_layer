from pathlib import Path

import pytest

from mocks.telemetry_generator import LABELS, SENSOR_TYPES, generate, main

START = "2026-10-02T00:00:00Z"
MESSAGE_KEYS = {"sensor_id", "cluster_id", "value", "unit", "timestamp", "metadata"}
METADATA_KEYS = {"lat", "lon", "packet_order", "type", "upper_range", "lower_range"}

TELEMETRY, LABEL_ROWS = generate()  # defaults: seed 42, 20 sensors, 600 s, rate 0.05


def lines_with(label):
    return [
        (i, TELEMETRY[i]) for i, row in enumerate(LABEL_ROWS) if row["label"] == label
    ]


def type_range(message):
    _, low, high = SENSOR_TYPES[message["cluster_id"]]
    return low, high


def test_same_seed_same_output_and_different_seed_differs():
    assert generate(seed=7) == generate(seed=7)
    assert generate(seed=7) != generate(seed=8)


def test_labels_are_line_aligned():
    assert len(TELEMETRY) == len(LABEL_ROWS)
    for i, (message, row) in enumerate(zip(TELEMETRY, LABEL_ROWS, strict=True)):
        assert row["line"] == i
        assert row["sensor_id"] == message["sensor_id"]
        assert row["label"] in LABELS


def test_every_line_has_the_agreed_schema():
    for message in TELEMETRY:
        assert set(message) == MESSAGE_KEYS
        assert message["cluster_id"] in SENSOR_TYPES
        assert message["timestamp"].endswith("Z")
        if message["metadata"] is not None:
            assert set(message["metadata"]) == METADATA_KEYS
            assert message["metadata"]["type"] == message["cluster_id"]


def test_edge_case_sensors_are_present():
    metadatas = [m["metadata"] for m in TELEMETRY]
    assert any(md is None for md in metadatas)
    assert any(
        md and md["upper_range"] is None and md["lower_range"] is None
        for md in metadatas
    )
    assert any(md and md["lat"] is None and md["lon"] is None for md in metadatas)


def test_too_few_sensors_is_rejected():
    with pytest.raises(ValueError):
        generate(sensors=6)


def test_normal_values_are_inside_the_type_range():
    for _, message in lines_with("normal"):
        low, high = type_range(message)
        assert low <= message["value"] <= high


def test_cli_writes_both_files(tmp_path: Path):
    main(["--sensors", "8", "--duration", "60", "--out", str(tmp_path)])
    telemetry = (tmp_path / "telemetry.jsonl").read_text().splitlines()
    labels = (tmp_path / "labels.jsonl").read_text().splitlines()
    assert len(telemetry) == len(labels) > 0
