# Synthetic Telemetry Generator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A seeded CLI in `mocks/` that writes labelled synthetic sensor telemetry (`telemetry.jsonl` + line-aligned `labels.jsonl`) in the agreed TelemetryData format.

**Architecture:** One stdlib-only module. Per sensor, `sensor_stream` walks one tick per second and yields `(arrival_time, message, label)` lines, injecting anomalies as it goes. `generate` merges all sensors by arrival time and splits the result into telemetry and labels. `main` is a thin argparse wrapper that writes two JSONL files.

**Tech Stack:** Python 3.12 standard library (`argparse`, `json`, `math`, `random`, `dataclasses`, `datetime`, `pathlib`), pytest, ruff, mypy, uv.

**Spec:** `docs/superpowers/specs/2026-10-02-telemetry-generator-design.md`

## Global Constraints

- Issue #40, branch `feat/40-synthetic-telemetry-generator` (already created and checked out; the spec is already committed on it).
- Standard library only: no new dependencies in `pyproject.toml`.
- All Python identifiers and JSON fields are snake_case.
- Message keys exactly: `sensor_id`, `cluster_id`, `value`, `unit`, `timestamp`, `metadata`; metadata keys exactly: `lat`, `lon`, `packet_order`, `type`, `upper_range`, `lower_range`.
- `cluster_id` = sensor type (top-level `str`); `packet_order` per sensor, starts at 1, never resets; timestamps ISO 8601 UTC with `Z`, whole seconds.
- Labels never appear in `telemetry.jsonl`.
- Every commit must pass `uv run ruff check .`, `uv run mypy .` and `uv run pytest tests -v` (this is what CI runs).
- Commit messages: no `Co-Authored-By` trailer, no "Generated with" line.
- Do NOT push and do NOT open a pull request. The user decides that.

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `mocks/.gitkeep` | Delete | replaced by `__init__.py` |
| `mocks/__init__.py` | Create (empty) | makes `mocks` a package so mypy and pytest see one module name |
| `mocks/telemetry_generator.py` | Create | the whole generator + CLI |
| `tests/generator/test_telemetry_generator.py` | Create | all generator tests |
| `pyproject.toml` | Modify (append) | `pythonpath = ["."]` so tests can `import mocks.telemetry_generator` |
| `.gitignore` | Create | ignore `mocks/out/` (generated data) |

---

### Task 1: Normal telemetry, edge-case sensors, CLI

**Files:**
- Delete: `mocks/.gitkeep`
- Create: `mocks/__init__.py`, `mocks/telemetry_generator.py`, `tests/generator/test_telemetry_generator.py`, `.gitignore`
- Modify: `pyproject.toml` (append at end)

**Interfaces:**
- Consumes: nothing.
- Produces (used by Tasks 2–3, keep names and signatures exactly):
  - constants `SENSOR_TYPES: dict[str, tuple[str, float, float]]` (type → unit, lower, upper), `SPOOF_SIGMAS = 5`, `REPLAY_MIN_AGE = 30`, `VALUE_ANOMALIES`, `PACKET_ANOMALIES`, `LABELS`
  - `Message = dict[str, Any]`
  - `type_signal(sensor_type: str, tick: int) -> float`
  - `noise_std(sensor_type: str) -> float`
  - `make_message(sensor: Sensor, value: float, timestamp: str, packet_order: int) -> Message`
  - `sensor_stream(sensor: Sensor, duration: int, anomaly_rate: float, start: datetime, rng: random.Random) -> list[tuple[float, Message, str]]` (replaced in Tasks 2 and 3)
  - `generate(seed=42, sensors=20, duration=600, anomaly_rate=0.05, start="2026-10-02T00:00:00Z") -> tuple[list[Message], list[dict[str, Any]]]`
  - `main(argv: list[str] | None = None) -> None`
  - test helpers `lines_with(label)`, `type_range(message)` in the test file

- [ ] **Step 1: Set up the package and test path**

```bash
git rm -q mocks/.gitkeep
```

Create `mocks/__init__.py` as an empty file.

Append to the end of `pyproject.toml` (the file currently has no trailing newline, so make sure the new section starts on its own line, after a blank line):

```toml

[tool.pytest.ini_options]
pythonpath = ["."]
```

Create `.gitignore`:

```gitignore
mocks/out/
```

- [ ] **Step 2: Write the failing tests**

Create `tests/generator/test_telemetry_generator.py`:

```python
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
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest tests/generator/test_telemetry_generator.py -v`
Expected: collection error, `ModuleNotFoundError: No module named 'mocks.telemetry_generator'`

- [ ] **Step 4: Write the module**

Create `mocks/telemetry_generator.py`:

```python
"""Synthetic telemetry generator with labelled anomalies (issue #40).

Writes ``telemetry.jsonl`` in the agreed TelemetryData format and a line-aligned
``labels.jsonl`` holding the ground-truth label of each line.

Run: uv run python mocks/telemetry_generator.py --seed 42 --out mocks/out/
"""

import argparse
import json
import math
import random
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# type -> (unit, lower_range, upper_range); picked for the Bab Alioua flooding scenario
SENSOR_TYPES: dict[str, tuple[str, float, float]] = {
    "water_level": ("cm", 0.0, 300.0),
    "rainfall": ("mm/h", 0.0, 100.0),
    "temperature": ("C", -5.0, 50.0),
    "traffic_flow": ("vehicles/min", 0.0, 120.0),
}
CENTER_LAT, CENTER_LON = 36.79, 10.18
NOISE_FRACTION = 0.01  # noise std as a fraction of the type's range width
SPOOF_SIGMAS = 5  # spoofed values sit at least this many noise stds off the signal
MIN_SENSORS = 7  # last 3 sensors are edge cases; each type keeps a normal sensor
REPLAY_MIN_AGE = 30  # replayed messages are at least this many readings old
VALUE_ANOMALIES = ("out_of_range", "spoofed", "stuck")
PACKET_ANOMALIES = ("duplicate", "replayed", "out_of_order", "packet_gap")
LABELS = ("normal", *VALUE_ANOMALIES, *PACKET_ANOMALIES)

Message = dict[str, Any]


@dataclass(frozen=True)
class Sensor:
    sensor_id: str
    sensor_type: str
    offset: float
    lat: float | None
    lon: float | None
    has_ranges: bool = True
    has_metadata: bool = True


def type_signal(sensor_type: str, tick: int) -> float:
    """Shared slow wave of a sensor type; every sensor of that type follows it."""
    _, low, high = SENSOR_TYPES[sensor_type]
    phase = list(SENSOR_TYPES).index(sensor_type)
    wave = math.sin(2 * math.pi * tick / 300 + phase)
    return low + (high - low) * (0.5 + 0.2 * wave)


def noise_std(sensor_type: str) -> float:
    _, low, high = SENSOR_TYPES[sensor_type]
    return NOISE_FRACTION * (high - low)


def make_sensors(count: int, rng: random.Random) -> list[Sensor]:
    """Round-robin over types; the last three sensors are the edge cases."""
    types = list(SENSOR_TYPES)
    sensors = []
    for i in range(count):
        sensor_type = types[i % len(types)]
        sensors.append(
            Sensor(
                sensor_id=f"{sensor_type}-{i // len(types) + 1:02d}",
                sensor_type=sensor_type,
                offset=rng.uniform(-2, 2) * noise_std(sensor_type),
                lat=round(CENTER_LAT + rng.uniform(-0.005, 0.005), 6),
                lon=round(CENTER_LON + rng.uniform(-0.005, 0.005), 6),
            )
        )
    sensors[-3] = replace(sensors[-3], has_ranges=False)
    sensors[-2] = replace(sensors[-2], lat=None, lon=None)
    sensors[-1] = replace(sensors[-1], has_metadata=False)
    return sensors


def make_message(
    sensor: Sensor, value: float, timestamp: str, packet_order: int
) -> Message:
    unit, low, high = SENSOR_TYPES[sensor.sensor_type]
    metadata = None
    if sensor.has_metadata:
        metadata = {
            "lat": sensor.lat,
            "lon": sensor.lon,
            "packet_order": packet_order,
            "type": sensor.sensor_type,
            "upper_range": high if sensor.has_ranges else None,
            "lower_range": low if sensor.has_ranges else None,
        }
    return {
        "sensor_id": sensor.sensor_id,
        "cluster_id": sensor.sensor_type,
        "value": round(value, 2),
        "unit": unit,
        "timestamp": timestamp,
        "metadata": metadata,
    }


def sensor_stream(
    sensor: Sensor,
    duration: int,
    anomaly_rate: float,
    start: datetime,
    rng: random.Random,
) -> list[tuple[float, Message, str]]:
    """One sensor's emitted lines as (arrival_time, message, label)."""
    _, low, high = SENSOR_TYPES[sensor.sensor_type]
    std = noise_std(sensor.sensor_type)
    lines: list[tuple[float, Message, str]] = []
    for tick in range(duration):
        signal = type_signal(sensor.sensor_type, tick)
        value = min(max(signal + sensor.offset + rng.gauss(0, std), low), high)
        timestamp = (start + timedelta(seconds=tick)).strftime("%Y-%m-%dT%H:%M:%SZ")
        message = make_message(sensor, value, timestamp, packet_order=tick + 1)
        lines.append((float(tick), message, "normal"))
    return lines


def generate(
    seed: int = 42,
    sensors: int = 20,
    duration: int = 600,
    anomaly_rate: float = 0.05,
    start: str = "2026-10-02T00:00:00Z",
) -> tuple[list[Message], list[dict[str, Any]]]:
    """Return (telemetry, labels), line-aligned and ordered by arrival."""
    if sensors < MIN_SENSORS:
        raise ValueError(f"need at least {MIN_SENSORS} sensors, got {sensors}")
    rng = random.Random(seed)
    start_at = datetime.fromisoformat(start)
    entries = []
    for index, sensor in enumerate(make_sensors(sensors, rng)):
        stream = sensor_stream(sensor, duration, anomaly_rate, start_at, rng)
        for seq, (arrival, message, label) in enumerate(stream):
            entries.append((arrival, index, seq, message, label))
    entries.sort(key=lambda entry: entry[:3])
    telemetry = [message for *_, message, _ in entries]
    labels = [
        {"line": line, "sensor_id": message["sensor_id"], "label": label}
        for line, (*_, message, label) in enumerate(entries)
    ]
    return telemetry, labels


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Synthetic telemetry generator (#40)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sensors", type=int, default=20)
    parser.add_argument("--duration", type=int, default=600, help="seconds")
    parser.add_argument("--anomaly-rate", type=float, default=0.05)
    parser.add_argument("--start", default="2026-10-02T00:00:00Z")
    parser.add_argument("--out", type=Path, default=Path("mocks/out"))
    args = parser.parse_args(argv)
    try:
        telemetry, labels = generate(
            args.seed, args.sensors, args.duration, args.anomaly_rate, args.start
        )
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "telemetry.jsonl", telemetry)
    write_jsonl(args.out / "labels.jsonl", labels)
    print(f"wrote {len(telemetry)} lines to {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests -v`
Expected: 8 passed (7 new + `test_smoke`)

- [ ] **Step 6: Lint and type-check**

Run: `uv run ruff check . && uv run mypy .`
Expected: `All checks passed!` and `Success: no issues found`

- [ ] **Step 7: Commit**

```bash
git add mocks/__init__.py mocks/telemetry_generator.py tests/generator/test_telemetry_generator.py pyproject.toml .gitignore
git commit -m "feat: generate normal synthetic telemetry with edge-case sensors (#40)"
```

(`mocks/.gitkeep` was already staged for deletion by `git rm` in Step 1.)

---

### Task 2: Value anomalies (`out_of_range`, `spoofed`, `stuck`)

**Files:**
- Modify: `mocks/telemetry_generator.py` (add `eligible_kinds`, replace `sensor_stream`)
- Modify: `tests/generator/test_telemetry_generator.py` (import line, new helpers and tests)

**Interfaces:**
- Consumes: everything Task 1 produces.
- Produces: `eligible_kinds(sensor: Sensor, tick: int, duration: int, last_value: float | None, history_len: int) -> list[str]` (Task 3 extends it); test helpers `previous_line(index, skip=("replayed",))` and `tick_of(message)`.

- [ ] **Step 1: Write the failing tests**

In `tests/generator/test_telemetry_generator.py`, replace the first lines:

```python
from pathlib import Path

import pytest

from mocks.telemetry_generator import LABELS, SENSOR_TYPES, generate, main
```

with:

```python
from datetime import datetime
from pathlib import Path

import pytest

from mocks.telemetry_generator import (
    LABELS,
    SENSOR_TYPES,
    SPOOF_SIGMAS,
    VALUE_ANOMALIES,
    generate,
    main,
    noise_std,
    type_signal,
)
```

Then append to the end of the file:

```python
def previous_line(index, skip=("replayed",)):
    """The closest earlier line of the same sensor, ignoring labels in `skip`."""
    sensor_id = TELEMETRY[index]["sensor_id"]
    for j in range(index - 1, -1, -1):
        same_sensor = TELEMETRY[j]["sensor_id"] == sensor_id
        if same_sensor and LABEL_ROWS[j]["label"] not in skip:
            return TELEMETRY[j]
    raise AssertionError(f"no earlier line for {sensor_id}")


def tick_of(message):
    at = datetime.fromisoformat(message["timestamp"])
    return int((at - datetime.fromisoformat(START)).total_seconds())


def test_value_anomalies_appear_with_defaults():
    assert set(VALUE_ANOMALIES) <= {row["label"] for row in LABEL_ROWS}


def test_out_of_range_values_are_outside_the_type_range():
    for _, message in lines_with("out_of_range"):
        low, high = type_range(message)
        assert not low <= message["value"] <= high


def test_spoofed_values_are_in_range_but_far_from_the_type_signal():
    for _, message in lines_with("spoofed"):
        low, high = type_range(message)
        sensor_type = message["cluster_id"]
        signal = type_signal(sensor_type, tick_of(message))
        assert low <= message["value"] <= high
        assert abs(message["value"] - signal) >= SPOOF_SIGMAS * noise_std(sensor_type)


def test_stuck_values_repeat_the_previous_reading():
    for i, message in lines_with("stuck"):
        assert message["value"] == previous_line(i)["value"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/generator/test_telemetry_generator.py -v`
Expected: `test_value_anomalies_appear_with_defaults` FAILS (no anomaly labels yet). The other three new tests pass vacuously because no line has those labels yet; that's why the "appear" test exists.

- [ ] **Step 3: Implement value anomalies**

In `mocks/telemetry_generator.py`, add this function directly above `sensor_stream`:

```python
def eligible_kinds(
    sensor: Sensor,
    tick: int,
    duration: int,
    last_value: float | None,
    history_len: int,
) -> list[str]:
    kinds = ["out_of_range", "spoofed"]
    if last_value is not None:
        kinds.append("stuck")
    return kinds
```

Then replace the whole `sensor_stream` function with:

```python
def sensor_stream(
    sensor: Sensor,
    duration: int,
    anomaly_rate: float,
    start: datetime,
    rng: random.Random,
) -> list[tuple[float, Message, str]]:
    """One sensor's emitted lines as (arrival_time, message, label)."""
    _, low, high = SENSOR_TYPES[sensor.sensor_type]
    width = high - low
    std = noise_std(sensor.sensor_type)
    lines: list[tuple[float, Message, str]] = []
    last_value: float | None = None  # value of the last line
    stuck_left, stuck_value = 0, 0.0

    for tick in range(duration):
        signal = type_signal(sensor.sensor_type, tick)
        value = min(max(signal + sensor.offset + rng.gauss(0, std), low), high)
        label = "normal"

        if stuck_left:
            label, value = "stuck", stuck_value
            stuck_left -= 1
        elif rng.random() < anomaly_rate:
            label = rng.choice(eligible_kinds(sensor, tick, duration, last_value, 0))
            if label == "out_of_range":
                excess = rng.uniform(0.1, 0.5) * width
                value = high + excess if rng.random() < 0.5 else low - excess
            elif label == "spoofed":
                shift = 3 * SPOOF_SIGMAS * std
                value = signal + shift if signal < low + width / 2 else signal - shift
            elif label == "stuck" and last_value is not None:
                stuck_value, stuck_left = last_value, rng.randint(5, 15) - 1
                value = stuck_value

        timestamp = (start + timedelta(seconds=tick)).strftime("%Y-%m-%dT%H:%M:%SZ")
        message = make_message(sensor, value, timestamp, packet_order=tick + 1)
        lines.append((float(tick), message, label))
        last_value = message["value"]
    return lines
```

Why these numbers: normal values stay within `offset (≤2σ) + noise` of the type signal, which itself stays in the middle 30–70 % of the range. Spoofed values sit `3 × SPOOF_SIGMAS = 15σ` (15 % of the range) away, so they stay inside the range but are clearly off from same-type peers. Out-of-range values are 10–50 % of the range width beyond a limit. Value anomalies use the type's range, so they also hit the null-range sensor, which tests #9's same-type range fallback.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests -v`
Expected: 12 passed

- [ ] **Step 5: Lint and type-check**

Run: `uv run ruff check . && uv run mypy .`
Expected: `All checks passed!` and `Success: no issues found`

- [ ] **Step 6: Commit**

```bash
git add mocks/telemetry_generator.py tests/generator/test_telemetry_generator.py
git commit -m "feat: inject labelled value anomalies into synthetic telemetry (#40)"
```

---

### Task 3: Packet anomalies (`duplicate`, `replayed`, `out_of_order`, `packet_gap`)

**Files:**
- Modify: `mocks/telemetry_generator.py` (extend `eligible_kinds`, replace `sensor_stream`)
- Modify: `tests/generator/test_telemetry_generator.py` (append tests)

**Interfaces:**
- Consumes: Task 1 and Task 2 code; test helpers `lines_with`, `previous_line`.
- Produces: final generator; nothing later depends on it.

- [ ] **Step 1: Write the failing tests**

Append to `tests/generator/test_telemetry_generator.py`:

```python
def max_order_before(index):
    """Highest packet_order the sensor of line `index` sent before that line."""
    sensor_id = TELEMETRY[index]["sensor_id"]
    return max(
        m["metadata"]["packet_order"]
        for m in TELEMETRY[:index]
        if m["sensor_id"] == sensor_id
    )


def test_every_label_appears_with_defaults():
    assert {row["label"] for row in LABEL_ROWS} == set(LABELS)


def test_duplicate_equals_the_previous_message():
    for i, message in lines_with("duplicate"):
        assert message == previous_line(i, skip=())


def test_replayed_message_is_old():
    for i, message in lines_with("replayed"):
        assert message["metadata"]["packet_order"] < max_order_before(i) - 1


def test_out_of_order_message_arrives_after_a_newer_one():
    for i, message in lines_with("out_of_order"):
        assert message["metadata"]["packet_order"] < max_order_before(i)


def test_packet_gap_skips_packet_orders():
    for i, message in lines_with("packet_gap"):
        assert message["metadata"]["packet_order"] - max_order_before(i) >= 3
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/generator/test_telemetry_generator.py -v`
Expected: `test_every_label_appears_with_defaults` FAILS (no packet labels yet); the other new tests pass vacuously.

- [ ] **Step 3: Implement packet anomalies**

In `eligible_kinds`, insert this block just before `return kinds`:

```python
    if sensor.has_metadata:  # packet anomalies need packet_order
        kinds.append("duplicate")
        if history_len > REPLAY_MIN_AGE:
            kinds.append("replayed")
        if tick < duration - 1:
            kinds.append("out_of_order")
        if tick + 5 < duration:  # up to 5 drops, then a labelled message
            kinds.append("packet_gap")
```

Then replace the whole `sensor_stream` function with:

```python
def sensor_stream(
    sensor: Sensor,
    duration: int,
    anomaly_rate: float,
    start: datetime,
    rng: random.Random,
) -> list[tuple[float, Message, str]]:
    """One sensor's emitted lines as (arrival_time, message, label)."""
    _, low, high = SENSOR_TYPES[sensor.sensor_type]
    width = high - low
    std = noise_std(sensor.sensor_type)
    lines: list[tuple[float, Message, str]] = []
    history: list[Message] = []  # messages sent so far, for replays
    last_value: float | None = None  # value of the last non-replayed line
    stuck_left, stuck_value = 0, 0.0
    drop_left, gap_next = 0, False
    held: Message | None = None  # delayed by out_of_order

    def emit(arrival: float, message: Message, label: str) -> None:
        nonlocal last_value
        lines.append((arrival, message, label))
        if label != "replayed":
            last_value = message["value"]

    for tick in range(duration):
        signal = type_signal(sensor.sensor_type, tick)
        value = min(max(signal + sensor.offset + rng.gauss(0, std), low), high)
        label = "normal"

        if drop_left:  # message lost in a gap
            drop_left -= 1
            gap_next = drop_left == 0
            continue
        if gap_next:
            label, gap_next = "packet_gap", False
        elif stuck_left:
            label, value = "stuck", stuck_value
            stuck_left -= 1
        elif held is None and rng.random() < anomaly_rate:
            label = rng.choice(
                eligible_kinds(sensor, tick, duration, last_value, len(history))
            )
            if label == "packet_gap":  # drop this message and 1-4 more
                drop_left = rng.randint(2, 5) - 1
                continue
            if label == "out_of_range":
                excess = rng.uniform(0.1, 0.5) * width
                value = high + excess if rng.random() < 0.5 else low - excess
            elif label == "spoofed":
                shift = 3 * SPOOF_SIGMAS * std
                value = signal + shift if signal < low + width / 2 else signal - shift
            elif label == "stuck" and last_value is not None:
                stuck_value, stuck_left = last_value, rng.randint(5, 15) - 1
                value = stuck_value

        timestamp = (start + timedelta(seconds=tick)).strftime("%Y-%m-%dT%H:%M:%SZ")
        message = make_message(sensor, value, timestamp, packet_order=tick + 1)
        if label == "out_of_order":
            held = message  # sent right after the next message
        else:
            copy_label = label if label in ("duplicate", "replayed") else None
            emit(float(tick), message, "normal" if copy_label else label)
            if held is not None:
                emit(tick + 0.1, held, "out_of_order")
                held = None
            if copy_label == "duplicate":
                emit(tick + 0.1, message, "duplicate")
            elif copy_label == "replayed":
                old = rng.choice(history[:-REPLAY_MIN_AGE])
                emit(tick + 0.2, old, "replayed")
        history.append(message)
    return lines
```

How each packet anomaly works (all arrival times within one sensor stay increasing, so the merge in `generate` keeps them in order):
- `duplicate`: the message is emitted normally, then the same message again at `tick + 0.1`, labelled on the copy.
- `replayed`: the current message is emitted normally, then a message at least `REPLAY_MIN_AGE` readings old is re-emitted at `tick + 0.2` with its old `packet_order` and timestamp.
- `out_of_order`: the message is held back and emitted at `next_tick + 0.1`, right after the next message. No new anomaly starts while a message is held.
- `packet_gap`: this message and 1–4 more are dropped (their `packet_order` numbers are skipped), and the first message after the gap is labelled.
- `last_value` ignores replayed lines, so a `stuck` run repeats the previous real reading.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests -v`
Expected: 17 passed

- [ ] **Step 5: Lint, type-check, and run the CLI**

Run: `uv run ruff check . && uv run mypy .`
Expected: `All checks passed!` and `Success: no issues found`

Run: `uv run python mocks/telemetry_generator.py`
Expected: `wrote 11892 lines to mocks/out` (exact count with default seed 42). Also check `git status` doesn't list `mocks/out/`.

- [ ] **Step 6: Commit**

```bash
git add mocks/telemetry_generator.py tests/generator/test_telemetry_generator.py
git commit -m "feat: inject labelled packet anomalies into synthetic telemetry (#40)"
```

- [ ] **Step 7: Stop and report**

Report the label counts to the user:

```bash
uv run python -c "import json, collections; print(collections.Counter(json.loads(l)['label'] for l in open('mocks/out/labels.jsonl')))"
```

Expected roughly: normal ≈ 10.6k, stuck ≈ 840, and 55–80 each for the other six labels. Do NOT push or open a PR. Ask the user.
