# Synthetic Telemetry Generator — Design

Issue: #40 · Branch: `feat/40-synthetic-telemetry-generator` · Squad: Data & AI

## Goal

Produce labelled synthetic sensor telemetry in the agreed `TelemetryData` format, so
Data & AI can build and test preprocessing (#9), the baseline model (#10), the pipeline
(#11) and evaluation (#12) before real data exists.

Out of scope: publishing to Kafka (owned by Dev/test, who can replay our file), weather
or daily-cycle realism, config files.

## Shape

- `mocks/telemetry_generator.py` — single module, standard library only.
- `tests/generator/test_telemetry_generator.py` — single test file.
- `pyproject.toml` — add `[tool.pytest.ini_options] pythonpath = ["."]` so tests can
  `import mocks.telemetry_generator`.
- `.gitignore` — ignore `mocks/out/`.

CLI:

```bash
uv run python mocks/telemetry_generator.py --seed 42 --sensors 20 --duration 600 --anomaly-rate 0.05 --out mocks/out/
```

| Option | Default | Meaning |
|---|---|---|
| `--seed` | 42 | RNG seed; same seed → byte-identical output |
| `--sensors` | 20 | number of sensors, minimum 7 (see edge cases) |
| `--duration` | 600 | seconds simulated; one reading per sensor per second |
| `--anomaly-rate` | 0.05 | per-reading probability that an anomaly event starts |
| `--start` | `2026-10-02T00:00:00Z` | timestamp of the first reading |
| `--out` | `mocks/out/` | output directory |

## Output

`telemetry.jsonl` — one message per line, interleaved across sensors in arrival order:

```json
{"sensor_id": "water_level-03", "cluster_id": "water_level", "value": 42.7, "unit": "cm",
 "timestamp": "2026-10-02T00:00:07Z",
 "metadata": {"lat": 36.7912, "lon": 10.1803, "packet_order": 8, "type": "water_level",
              "upper_range": 300.0, "lower_range": 0.0}}
```

`labels.jsonl` — line-aligned with telemetry (0-based `line`):

```json
{"line": 7, "sensor_id": "water_level-03", "label": "normal"}
```

Labels: `normal`, `out_of_range`, `spoofed`, `stuck`, `duplicate`, `replayed`,
`out_of_order`, `packet_gap`. Labels never appear in `telemetry.jsonl`.

## Schema defaults (open with the lead, listed in the PR)

- `cluster_id`: top-level `str`, equal to the sensor type.
- `packet_order`: per sensor, starts at 1, increments per original message, never resets.
- `timestamp`: ISO 8601 UTC with `Z` suffix, whole seconds.

## Sensors and normal values

Sensor types (chosen to fit the Bab Alioua flooding scenario; not from the report):

| Type | Unit | lower_range | upper_range |
|---|---|---|---|
| `water_level` | cm | 0 | 300 |
| `rainfall` | mm/h | 0 | 100 |
| `temperature` | C | -5 | 50 |
| `traffic_flow` | vehicles/min | 0 | 120 |

- Sensors are assigned to types round-robin; id = `<type>-<NN>` (e.g. `rainfall-02`).
- Location: Bab Alioua centre (36.79, 10.18) plus small random jitter, fixed per sensor.
- Value = shared per-type slow wave + per-sensor offset + Gaussian noise, clamped inside
  the type's range. Same-type sensors therefore move together, which makes `spoofed`
  detectable by comparing against same-type neighbours.

## Anomalies

At each reading, with probability `--anomaly-rate`, an anomaly event starts on that
sensor; its kind is picked uniformly among the kinds the sensor is eligible for. Exactly
the affected line(s) get the label.

| Label | Injection | Labelled line |
|---|---|---|
| `out_of_range` | value set outside the type's range | that reading |
| `spoofed` | value inside range but ≥ 5 noise-std away from the type's shared signal | that reading |
| `stuck` | value frozen for 5–15 consecutive readings | every frozen reading after the first |
| `duplicate` | message emitted twice in a row | the second copy |
| `replayed` | a message ≥ 30 readings old is re-emitted (old `packet_order` and timestamp) | the re-emitted copy |
| `out_of_order` | two consecutive messages of the sensor are emitted swapped | the one that arrives late |
| `packet_gap` | 2–5 messages dropped; their `packet_order` numbers are skipped | first message after the gap |

Value anomalies (`out_of_range`, `spoofed`, `stuck`) use the type's range, so they apply
to sensors with null ranges too (this exercises #9's same-type range fallback). Packet
anomalies need `packet_order`, so sensors with `metadata: null` don't get them.

## Edge cases

The last three sensors are fixed edge cases (hence `--sensors` ≥ 7, so each type keeps at
least one normal sensor). Their normal lines are still labelled `normal`.

- one sensor with `upper_range` and `lower_range` null
- one sensor with `lat` and `lon` null
- one sensor with `metadata: null`

## Tests

One file, `tests/generator/test_telemetry_generator.py`:

- Same seed → identical output; different seed → different output.
- Every telemetry line has exactly the agreed keys; line counts of the two files match.
- Every label kind appears with default options.
- Label correctness: `out_of_range` values are outside the type range; `normal` and
  `spoofed` values are inside; a `duplicate` equals the previous message of its sensor;
  `replayed` has a `packet_order` lower than the sensor's latest; `out_of_order` has a
  lower `packet_order` than the message before it; `packet_gap` skips `packet_order`
  numbers; `stuck` values equal the previous reading.
- Edge-case sensors present with the expected nulls.
- `ruff check .`, `mypy .`, `pytest` clean.
