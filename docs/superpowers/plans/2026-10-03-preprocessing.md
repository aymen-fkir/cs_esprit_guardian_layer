# Preprocessing Pipeline (#9) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `Preprocessor` that turns one 20 s window of raw telemetry (agreed schema, plain dicts) into a fixed set of features per sensor — dedup + packet counters, normalized value features, signal-decoupling features, spatial deltas — plus two research scripts that argue which decoupling method and which training setup to use for one model across all sensor types.

**Architecture:** Small single-purpose modules under `src/guardian_layer/preprocessing/` (`messages`, `deduplication`, `features`, `decoupling`, `spatial`) chained by `preprocessor.Preprocessor.process(window) -> {sensor_id: {feature: float}}`. Research scripts in `research/` reuse the same `Preprocessor` on labelled windows from the merged synthetic generator (`mocks/telemetry_generator.py`).

**Tech Stack:** Python 3.12, numpy (runtime), scikit-learn (dev-only, research), pytest, ruff, mypy, uv.

**Spec:** `docs/superpowers/specs/2026-10-03-preprocessing-design.md`

## Global Constraints

- Issue #9, branch `feat/9-preprocessing-pipeline` (already created from up-to-date `main` and checked out; the spec is committed on it).
- Messages are plain dicts in the agreed schema. Do NOT import unmerged code (no Dev `Sensor` from PR #38, no storage from PR #42).
- All `metadata` is optional, including `type`; some messages have no `metadata` at all.
- Every sensor gets the same feature keys (`feature_keys(method)`); a value that can't be computed is `0.0`.
- Do NOT edit `pyproject.toml` config sections. Dependencies only via `uv add numpy` and `uv add --dev scikit-learn` (they edit the dependency lists and `uv.lock` — that is allowed). No `conftest.py` (owned by the testing team).
- Tests live in `tests/preprocessing/`. snake_case everywhere. Comment the code (docstrings as given).
- Every commit must pass `uv run ruff check .`, `uv run ruff format --check <changed files>`, `uv run mypy .`, `uv run pytest tests -v`.
- Commit messages: no `Co-Authored-By` trailer, no "Generated with" line.
- Do NOT push and do NOT open a pull request.

## File Structure

| File | Responsibility |
|---|---|
| `src/guardian_layer/preprocessing/__init__.py` | package docstring; Task 5 adds exports |
| `src/guardian_layer/preprocessing/messages.py` | `Message` type + safe field readers (metadata may be absent) — shared by all modules (small addition to the spec's file list) |
| `src/guardian_layer/preprocessing/deduplication.py` | `deduplicate()`: unique messages + packet counters |
| `src/guardian_layer/preprocessing/features.py` | series, range fallback, normalization, resampling, value features |
| `src/guardian_layer/preprocessing/decoupling.py` | `decompose()` with methods `none` / `fft` / `haar` |
| `src/guardian_layer/preprocessing/spatial.py` | k=5 nearest same-cluster neighbour deltas |
| `src/guardian_layer/preprocessing/preprocessor.py` | `Preprocessor`, `feature_keys`, `DEFAULT_METHOD` |
| `tests/preprocessing/message_factory.py` | `make_message()` test helper (pytest puts this folder on `sys.path`, so tests `from message_factory import make_message`) |
| `tests/preprocessing/test_*.py` | one test file per module |
| `research/__init__.py`, `research/common.py` | labelled windows, feature matrices, metrics, markdown table |
| `research/decoupling/compare.py` + `results.md` | decoupling method comparison and argument |
| `research/general_model/explore.py` + `results.md` | one-model-for-all-types exploration and argument |

Baseline: on `main`, `uv run pytest tests -q` reports 19 passed.

---

### Task 1: Message accessors and deduplication

**Files:**
- Create: `src/guardian_layer/preprocessing/__init__.py`, `src/guardian_layer/preprocessing/messages.py`, `src/guardian_layer/preprocessing/deduplication.py`
- Create (tests): `tests/preprocessing/message_factory.py`, `tests/preprocessing/test_deduplication.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `messages.Message = dict[str, Any]`, `metadata_field(message, key) -> Any`, `cluster_key(message) -> str`, `timestamp_seconds(message) -> float`
  - `deduplication.COUNTER_KEYS: tuple[str, ...]` = `("duplicate_count", "out_of_order_count", "replay_count", "packet_gap_max")`, `OUT_OF_ORDER_TOLERANCE = 2`
  - `deduplication.deduplicate(window: list[Message]) -> tuple[list[Message], dict[str, dict[str, float]]]`
  - test helper `make_message(sensor_id="water_level-01", value=10.0, second=0, *, packet_order=None, cluster_id="water_level", lat=36.79, lon=10.18, lower_range=0.0, upper_range=100.0, with_metadata=True) -> dict[str, Any]`

- [ ] **Step 1: Create the package marker**

Create `src/guardian_layer/preprocessing/__init__.py` containing only:

```python
"""Preprocessing for #9: dedup, decoupling and features per 20 s window."""
```

- [ ] **Step 2: Write the test helper and the failing tests**

Create `tests/preprocessing/message_factory.py`:

```python
"""Build telemetry messages in the agreed schema for preprocessing tests."""

from typing import Any


def make_message(
    sensor_id: str = "water_level-01",
    value: float = 10.0,
    second: int = 0,
    *,
    packet_order: int | None = None,
    cluster_id: str | None = "water_level",
    lat: float | None = 36.79,
    lon: float | None = 10.18,
    lower_range: float | None = 0.0,
    upper_range: float | None = 100.0,
    with_metadata: bool = True,
) -> dict[str, Any]:
    """One message at 00:00:<second>Z; packet_order defaults to second + 1."""
    message: dict[str, Any] = {
        "sensor_id": sensor_id,
        "cluster_id": cluster_id,
        "value": value,
        "unit": "cm",
        "timestamp": f"2026-10-02T00:00:{second:02d}Z",
        "metadata": None,
    }
    if with_metadata:
        message["metadata"] = {
            "lat": lat,
            "lon": lon,
            "packet_order": second + 1 if packet_order is None else packet_order,
            "type": cluster_id,
            "upper_range": upper_range,
            "lower_range": lower_range,
        }
    return message
```

Create `tests/preprocessing/test_deduplication.py`:

```python
from message_factory import make_message

from guardian_layer.preprocessing.deduplication import COUNTER_KEYS, deduplicate


def orders(*packet_orders: int) -> list[dict]:
    """One sensor's messages arriving with these packet_orders, in this order."""
    return [
        make_message(second=i, packet_order=order)
        for i, order in enumerate(packet_orders)
    ]


def test_duplicate_is_dropped_and_counted():
    first = make_message(second=0)
    unique, counters = deduplicate([first, make_message(second=1), dict(first)])
    assert len(unique) == 2
    assert unique[0] is first
    assert counters["water_level-01"]["duplicate_count"] == 1


def test_messages_without_metadata_dedup_on_exact_content():
    repeat = make_message(second=0, with_metadata=False)
    changed = make_message(second=0, value=99.0, with_metadata=False)
    unique, counters = deduplicate([repeat, dict(repeat), changed])
    assert unique == [repeat, changed]
    assert counters["water_level-01"] == {
        "duplicate_count": 1.0,
        "out_of_order_count": 0.0,
        "replay_count": 0.0,
        "packet_gap_max": 0.0,
    }


def test_small_step_back_is_out_of_order():
    _, counters = deduplicate(orders(1, 2, 4, 3))
    assert counters["water_level-01"]["out_of_order_count"] == 1
    assert counters["water_level-01"]["replay_count"] == 0
    assert counters["water_level-01"]["packet_gap_max"] == 0


def test_far_step_back_is_a_replay_and_does_not_fake_a_gap():
    _, counters = deduplicate(orders(10, 11, 12, 3))
    assert counters["water_level-01"]["replay_count"] == 1
    assert counters["water_level-01"]["out_of_order_count"] == 0
    assert counters["water_level-01"]["packet_gap_max"] == 0


def test_largest_missing_run_is_the_packet_gap():
    _, counters = deduplicate(orders(1, 2, 6, 7, 9))
    assert counters["water_level-01"]["packet_gap_max"] == 3


def test_every_sensor_gets_every_counter():
    window = [make_message("a"), make_message("b", with_metadata=False)]
    _, counters = deduplicate(window)
    assert set(counters) == {"a", "b"}
    for counts in counters.values():
        assert tuple(counts) == COUNTER_KEYS
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest tests/preprocessing/test_deduplication.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'guardian_layer.preprocessing.deduplication'`

- [ ] **Step 4: Write the modules**

Create `src/guardian_layer/preprocessing/messages.py`:

```python
"""Read fields from telemetry messages in the agreed schema (plain dicts).

All of ``metadata`` is optional and may be missing entirely, so every metadata read
goes through ``metadata_field``.
"""

from datetime import datetime
from typing import Any

Message = dict[str, Any]


def metadata_field(message: Message, key: str) -> Any:
    """Value of ``metadata[key]``, or None when metadata or the key is missing."""
    metadata = message.get("metadata") or {}
    return metadata.get(key)


def cluster_key(message: Message) -> str:
    """Group of the sensor: cluster_id, else metadata.type, else its own id."""
    cluster = message.get("cluster_id") or metadata_field(message, "type")
    return str(cluster or message["sensor_id"])


def timestamp_seconds(message: Message) -> float:
    """ISO 8601 timestamp as seconds since the epoch."""
    return datetime.fromisoformat(message["timestamp"]).timestamp()
```

Create `src/guardian_layer/preprocessing/deduplication.py`:

```python
"""Drop repeated messages within one window and count packet-level problems.

Stateless on purpose: consecutive 20 s windows overlap, so a message legitimately
appears in two windows and must not be dropped the second time.
"""

from typing import Any

from guardian_layer.preprocessing.messages import Message, metadata_field

COUNTER_KEYS = (
    "duplicate_count",
    "out_of_order_count",
    "replay_count",
    "packet_gap_max",
)
# packet_order this far behind the highest seen is reordering; further is a replay
OUT_OF_ORDER_TOLERANCE = 2


def dedup_key(message: Message) -> tuple[Any, ...]:
    """(sensor_id, packet_order), or the exact content when there's no packet_order."""
    order = metadata_field(message, "packet_order")
    if order is not None:
        return (message["sensor_id"], order)
    return (message["sensor_id"], message["timestamp"], message["value"])


def deduplicate(
    window: list[Message],
) -> tuple[list[Message], dict[str, dict[str, float]]]:
    """Return the window without repeats, plus packet counters per sensor.

    ``window`` must be in arrival order; the first arrival of each key is kept.
    """
    seen: set[tuple[Any, ...]] = set()
    unique: list[Message] = []
    counters: dict[str, dict[str, float]] = {}
    highest: dict[str, int] = {}  # highest packet_order seen so far, per sensor
    received: dict[str, set[int]] = {}  # in-sequence packet_orders, for gaps

    for message in window:
        sensor_id = message["sensor_id"]
        counts = counters.setdefault(sensor_id, dict.fromkeys(COUNTER_KEYS, 0.0))
        key = dedup_key(message)
        if key in seen:
            counts["duplicate_count"] += 1
            continue
        seen.add(key)
        unique.append(message)

        order = metadata_field(message, "packet_order")
        if order is None:
            continue
        behind = highest.get(sensor_id, order) - order
        if behind > OUT_OF_ORDER_TOLERANCE:
            counts["replay_count"] += 1
            continue  # an old packet would fake a huge gap
        if behind > 0:
            counts["out_of_order_count"] += 1
        highest[sensor_id] = max(highest.get(sensor_id, order), order)
        received.setdefault(sensor_id, set()).add(order)

    for sensor_id, orders in received.items():
        ordered = sorted(orders)
        gaps = [
            after - before - 1
            for before, after in zip(ordered, ordered[1:], strict=False)
        ]
        counters[sensor_id]["packet_gap_max"] = float(max(gaps, default=0))
    return unique, counters
```

Notes: `zip(..., strict=False)` is required by ruff rule B905. Replays are excluded from the gap calculation because an old packet_order would otherwise look like a huge gap.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests -v`
Expected: 25 passed (6 new + 19 existing)

- [ ] **Step 6: Lint, format-check, type-check**

Run: `uv run ruff check . && uv run ruff format --check src/guardian_layer/preprocessing tests/preprocessing && uv run mypy .`
Expected: `All checks passed!`, `... files already formatted`, `Success: no issues found`

- [ ] **Step 7: Commit**

```bash
git add src/guardian_layer/preprocessing tests/preprocessing
git commit -m "feat: deduplicate telemetry windows and count packet anomalies (#9)"
```

---

### Task 2: Normalization, resampling and value features

**Files:**
- Modify: `pyproject.toml` + `uv.lock` (only via `uv add numpy`)
- Create: `src/guardian_layer/preprocessing/features.py`
- Create (tests): `tests/preprocessing/test_features.py`

**Interfaces:**
- Consumes: `messages.Message`, `metadata_field`, `timestamp_seconds`; test helper `make_message`.
- Produces (`features.py`):
  - `Array = npt.NDArray[np.float64]`
  - `VALUE_KEYS: tuple[str, ...]` (8 keys, see code), `ROLLING_SAMPLES = 5`
  - `sensor_series(messages: list[Message]) -> tuple[Array, Array]` (times in seconds, values; sorted by time)
  - `find_range(messages: list[Message], cluster_messages: list[Message]) -> tuple[float, float] | None`
  - `normalize(values: Array, value_range: tuple[float, float] | None) -> Array`
  - `resample(times: Array, values: Array) -> Array`
  - `value_features(times: Array, values: Array, has_range: bool) -> dict[str, float]`

- [ ] **Step 1: Add numpy**

Run: `uv add numpy`
Expected: `pyproject.toml` `dependencies` gains `"numpy>=..."`, `uv.lock` updates. Do not touch any other part of `pyproject.toml`.

- [ ] **Step 2: Write the failing tests**

Create `tests/preprocessing/test_features.py`:

```python
import numpy as np
import pytest
from message_factory import make_message

from guardian_layer.preprocessing.features import (
    VALUE_KEYS,
    find_range,
    normalize,
    resample,
    sensor_series,
    value_features,
)


def test_series_is_sorted_by_time():
    late, early = make_message(second=5, value=2.0), make_message(second=1, value=1.0)
    times, values = sensor_series([late, early])
    assert times[1] - times[0] == 4
    assert values.tolist() == [1.0, 2.0]


def test_own_range_wins():
    own = make_message(lower_range=0.0, upper_range=10.0)
    peer = make_message("water_level-02", lower_range=0.0, upper_range=500.0)
    assert find_range([own], [own, peer]) == (0.0, 10.0)


def test_range_falls_back_to_the_cluster_then_to_none():
    no_range = make_message(lower_range=None, upper_range=None)
    peer = make_message("water_level-02", lower_range=0.0, upper_range=500.0)
    assert find_range([no_range], [no_range, peer]) == (0.0, 500.0)
    assert find_range([no_range], [no_range]) is None


def test_range_scaling_maps_the_range_to_zero_one():
    values = np.array([0.0, 50.0, 100.0, 150.0])
    assert normalize(values, (0.0, 100.0)).tolist() == [0.0, 0.5, 1.0, 1.5]


def test_without_range_values_are_z_scored():
    scaled = normalize(np.array([1.0, 2.0, 3.0]), None)
    assert scaled.mean() == pytest.approx(0.0)
    assert scaled.std() == pytest.approx(1.0)
    assert normalize(np.array([4.0, 4.0]), None).tolist() == [0.0, 0.0]


def test_resample_fills_gaps_on_a_one_second_grid():
    resampled = resample(np.array([0.0, 3.0]), np.array([0.0, 3.0]))
    assert resampled.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_stuck_series_is_flat():
    times = np.arange(6, dtype=float)
    features = value_features(times, np.full(6, 0.4), has_range=True)
    assert features["flatline_ratio"] == 1.0
    assert features["rate_of_change_max_abs"] == 0.0
    assert features["has_range"] == 1.0


def test_jump_gives_a_high_rate_of_change():
    times = np.arange(6, dtype=float)
    values = np.array([0.4, 0.4, 0.4, 0.9, 0.4, 0.4])
    features = value_features(times, values, has_range=True)
    assert features["rate_of_change_max_abs"] == pytest.approx(0.5)
    assert features["rolling_variance_max"] > 0


def test_features_always_have_the_same_keys():
    empty = value_features(np.array([]), np.array([]), has_range=False)
    single = value_features(np.array([0.0]), np.array([0.5]), has_range=False)
    assert tuple(empty) == tuple(single) == VALUE_KEYS
    assert single["sample_count"] == 1.0
    assert single["rate_of_change_mean_abs"] == 0.0
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest tests/preprocessing/test_features.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'guardian_layer.preprocessing.features'`

- [ ] **Step 4: Write the module**

Create `src/guardian_layer/preprocessing/features.py`:

```python
"""Turn one sensor's readings into a normalized series and value features."""

import numpy as np
import numpy.typing as npt

from guardian_layer.preprocessing.messages import (
    Message,
    metadata_field,
    timestamp_seconds,
)

Array = npt.NDArray[np.float64]

VALUE_KEYS = (
    "sample_count",
    "has_range",
    "mean",
    "variance",
    "rolling_variance_max",
    "rate_of_change_mean_abs",
    "rate_of_change_max_abs",
    "flatline_ratio",
)
ROLLING_SAMPLES = 5  # sub-window length for rolling variance


def sensor_series(messages: list[Message]) -> tuple[Array, Array]:
    """Timestamps (seconds) and raw values of one sensor, sorted by time."""
    pairs = sorted((timestamp_seconds(m), float(m["value"])) for m in messages)
    times = np.array([time for time, _ in pairs], dtype=np.float64)
    values = np.array([value for _, value in pairs], dtype=np.float64)
    return times, values


def find_range(
    messages: list[Message], cluster_messages: list[Message]
) -> tuple[float, float] | None:
    """The sensor's own range, else one from its cluster in this window, else None."""
    for message in (*messages, *cluster_messages):
        low = metadata_field(message, "lower_range")
        high = metadata_field(message, "upper_range")
        if low is not None and high is not None and high > low:
            return float(low), float(high)
    return None


def normalize(values: Array, value_range: tuple[float, float] | None) -> Array:
    """Scale to 0-1 inside the range; without a range, z-score within the window."""
    if value_range is not None:
        low, high = value_range
        return (values - low) / (high - low)
    std = values.std()
    if std == 0:
        return np.zeros_like(values)
    return (values - values.mean()) / std


def resample(times: Array, values: Array) -> Array:
    """Values on a 1-second grid, filling gaps by linear interpolation."""
    if len(values) < 2:
        return values.copy()
    grid = np.arange(times[0], times[-1] + 0.5, 1.0)
    return np.interp(grid, times, values)


def value_features(times: Array, values: Array, has_range: bool) -> dict[str, float]:
    """Level, spread, change and flatline features of one normalized series."""
    features = dict.fromkeys(VALUE_KEYS, 0.0)
    features["sample_count"] = float(len(values))
    features["has_range"] = float(has_range)
    if len(values) == 0:
        return features
    features["mean"] = float(values.mean())
    features["variance"] = float(values.var())
    if len(values) >= ROLLING_SAMPLES:
        windows = np.lib.stride_tricks.sliding_window_view(values, ROLLING_SAMPLES)
        features["rolling_variance_max"] = float(windows.var(axis=1).max())
    if len(values) >= 2:
        steps, changes = np.diff(times), np.diff(values)
        moving = steps > 0
        if moving.any():
            rates = np.abs(changes[moving] / steps[moving])
            features["rate_of_change_mean_abs"] = float(rates.mean())
            features["rate_of_change_max_abs"] = float(rates.max())
        features["flatline_ratio"] = float(np.mean(changes == 0))
    return features
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests -v`
Expected: 34 passed

- [ ] **Step 6: Lint, format-check, type-check**

Run: `uv run ruff check . && uv run ruff format --check src/guardian_layer/preprocessing tests/preprocessing && uv run mypy .`
Expected: all clean

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock src/guardian_layer/preprocessing/features.py tests/preprocessing/test_features.py
git commit -m "feat: normalize sensor series and compute value features (#9)"
```

---

### Task 3: Signal decoupling methods

**Files:**
- Create: `src/guardian_layer/preprocessing/decoupling.py`
- Create (tests): `tests/preprocessing/test_decoupling.py`

**Interfaces:**
- Consumes: numpy (added in Task 2).
- Produces (`decoupling.py`):
  - `METHOD_KEYS: dict[str, tuple[str, ...]]` — `"none": ()`, `"fft": ("fft_low", "fft_mid", "fft_high", "fft_peak")`, `"haar": ("haar_d1_energy", "haar_d2_energy", "haar_d3_energy", "haar_d1_max_abs")`
  - `MIN_SAMPLES = 4`, `HAAR_LEVELS = 3`
  - `decompose(values: Array, method: str) -> dict[str, float]` — raises `ValueError` for an unknown method

- [ ] **Step 1: Write the failing tests**

Create `tests/preprocessing/test_decoupling.py`:

```python
import numpy as np
import pytest

from guardian_layer.preprocessing.decoupling import METHOD_KEYS, decompose

SECONDS = np.arange(16, dtype=float)


@pytest.mark.parametrize("method", ["fft", "haar"])
def test_constant_signal_has_no_component_energy(method):
    features = decompose(np.full(16, 0.5), method)
    assert all(value == 0.0 for value in features.values())


@pytest.mark.parametrize("method", list(METHOD_KEYS))
def test_keys_are_fixed_per_method_even_with_too_few_samples(method):
    assert tuple(decompose(np.array([0.1, 0.9]), method)) == METHOD_KEYS[method]
    assert tuple(decompose(np.sin(SECONDS), method)) == METHOD_KEYS[method]


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        decompose(SECONDS, "wavelet9000")


def test_fft_puts_slow_and_fast_signals_in_different_bands():
    slow = decompose(np.sin(2 * np.pi * SECONDS / 16), "fft")
    fast = decompose(np.where(SECONDS % 2 == 0, 1.0, -1.0), "fft")  # Nyquist
    assert slow["fft_low"] > 0.9
    assert fast["fft_high"] > 0.9
    assert fast["fft_peak"] == pytest.approx(1.0)


def test_haar_spots_a_single_spike():
    smooth = np.linspace(0.3, 0.5, 16)
    spiky = smooth.copy()
    spiky[9] += 0.5
    assert decompose(spiky, "haar")["haar_d1_max_abs"] > 0.3
    assert decompose(smooth, "haar")["haar_d1_max_abs"] < 0.01
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/preprocessing/test_decoupling.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'guardian_layer.preprocessing.decoupling'`

- [ ] **Step 3: Write the module**

Create `src/guardian_layer/preprocessing/decoupling.py`:

```python
"""Signal decoupling: decompose a series into components, summarized as numbers.

Each method returns fixed keys so one model can take any sensor type. Which method
to keep is decided by research/decoupling/compare.py.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

MIN_SAMPLES = 4  # fewer readings than this give all-zero decoupling features
HAAR_LEVELS = 3
METHOD_KEYS: dict[str, tuple[str, ...]] = {
    "none": (),
    "fft": ("fft_low", "fft_mid", "fft_high", "fft_peak"),
    "haar": ("haar_d1_energy", "haar_d2_energy", "haar_d3_energy", "haar_d1_max_abs"),
}


def fft_features(values: Array) -> dict[str, float]:
    """Energy share in low/mid/high thirds of the spectrum, and the peak frequency."""
    features = dict.fromkeys(METHOD_KEYS["fft"], 0.0)
    energy = np.abs(np.fft.rfft(values - values.mean()))[1:] ** 2  # drop DC
    total = energy.sum()
    if total == 0:  # constant signal
        return features
    low, mid, high = np.array_split(energy, 3)
    features["fft_low"] = float(low.sum() / total)
    features["fft_mid"] = float(mid.sum() / total)
    features["fft_high"] = float(high.sum() / total)
    # bin i+1 of n/2 is the fraction of the Nyquist frequency
    features["fft_peak"] = float((energy.argmax() + 1) / (len(values) / 2))
    return features


def haar_features(values: Array) -> dict[str, float]:
    """Haar wavelet detail energy per level, and the largest level-1 detail."""
    features = dict.fromkeys(METHOD_KEYS["haar"], 0.0)
    approx = values[-(2 ** int(np.log2(len(values)))) :]  # last 2^k samples
    for level in range(1, HAAR_LEVELS + 1):
        if len(approx) < 2:
            break
        pairs = approx.reshape(-1, 2)
        detail = (pairs[:, 0] - pairs[:, 1]) / np.sqrt(2)
        approx = (pairs[:, 0] + pairs[:, 1]) / np.sqrt(2)
        features[f"haar_d{level}_energy"] = float(np.mean(detail**2))
        if level == 1:
            features["haar_d1_max_abs"] = float(np.abs(detail).max())
    return features


DECOMPOSERS: dict[str, Callable[[Array], dict[str, float]]] = {
    "fft": fft_features,
    "haar": haar_features,
}


def decompose(values: Array, method: str) -> dict[str, float]:
    """Decoupling features of a 1-second-grid series with the given method."""
    if method not in METHOD_KEYS:
        raise ValueError(f"unknown decoupling method: {method}")
    if method == "none" or len(values) < MIN_SAMPLES:
        return dict.fromkeys(METHOD_KEYS[method], 0.0)
    return DECOMPOSERS[method](values)
```

How the methods work:
- `fft`: removes the mean, takes the real FFT, drops the DC bin, and reports each third of the spectrum's share of the energy (they sum to 1; all 0 for a constant signal) plus the strongest bin as a fraction of the Nyquist frequency.
- `haar`: takes the last 2^k samples, repeatedly splits pairs into average (`approx`) and difference (`detail`) parts for up to 3 levels, and reports the mean squared detail per level plus the largest level-1 detail — a single spike shows up there; a stuck sensor gives zeros.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests -v`
Expected: 42 passed

- [ ] **Step 5: Lint, format-check, type-check**

Run: `uv run ruff check . && uv run ruff format --check src/guardian_layer/preprocessing tests/preprocessing && uv run mypy .`
Expected: all clean

- [ ] **Step 6: Commit**

```bash
git add src/guardian_layer/preprocessing/decoupling.py tests/preprocessing/test_decoupling.py
git commit -m "feat: add fft and haar signal decoupling features (#9)"
```

---

### Task 4: Spatial neighbour deltas

**Files:**
- Create: `src/guardian_layer/preprocessing/spatial.py`
- Create (tests): `tests/preprocessing/test_spatial.py`

**Interfaces:**
- Consumes: `messages.Message`, `metadata_field`; test helper `make_message`.
- Produces (`spatial.py`):
  - `SPATIAL_KEYS = ("spatial_delta_mean", "spatial_delta_last", "neighbor_count")`, `NEIGHBORS = 5`
  - `@dataclass(frozen=True) SensorSummary(sensor_id: str, cluster: str, lat: float | None, lon: float | None, mean: float, last: float)`
  - `location(messages: list[Message]) -> tuple[float | None, float | None]`
  - `haversine_km(lat1, lon1, lat2, lon2) -> float`
  - `neighbors(sensor: SensorSummary, sensors: list[SensorSummary]) -> list[SensorSummary]`
  - `spatial_features(sensors: list[SensorSummary]) -> dict[str, dict[str, float]]`

- [ ] **Step 1: Write the failing tests**

Create `tests/preprocessing/test_spatial.py`:

```python
import pytest
from message_factory import make_message

from guardian_layer.preprocessing.spatial import (
    SPATIAL_KEYS,
    SensorSummary,
    location,
    neighbors,
    spatial_features,
)


def summary(sensor_id, mean=0.5, last=0.5, lat=36.79, lon=10.18, cluster="water"):
    return SensorSummary(sensor_id, cluster, lat, lon, mean, last)


def test_location_skips_messages_without_coordinates():
    messages = [make_message(lat=None, lon=None), make_message(lat=1.0, lon=2.0)]
    assert location(messages) == (1.0, 2.0)
    assert location([make_message(with_metadata=False)]) == (None, None)


def test_neighbors_are_the_five_nearest_in_the_cluster():
    center = summary("center")
    peers = [summary(f"p{i}", lat=36.79 + i * 0.001) for i in range(1, 8)]
    other_cluster = summary("far", lat=36.79, cluster="rain")
    chosen = neighbors(center, [center, *peers, other_cluster])
    assert [peer.sensor_id for peer in chosen] == ["p1", "p2", "p3", "p4", "p5"]


def test_without_coordinates_the_whole_cluster_is_used():
    lost = summary("lost", lat=None, lon=None)
    peers = [summary(f"p{i}", lat=36.79 + i) for i in range(1, 8)]
    assert len(neighbors(lost, [lost, *peers])) == 7


def test_spoofed_sensor_stands_out_from_its_neighbours():
    normal = [summary(f"p{i}", mean=0.5, last=0.5) for i in range(3)]
    spoofed = summary("spoofed", mean=0.8, last=0.9)
    features = spatial_features([spoofed, *normal])
    assert features["spoofed"]["spatial_delta_mean"] == pytest.approx(0.3)
    assert features["spoofed"]["spatial_delta_last"] == pytest.approx(0.4)
    assert features["spoofed"]["neighbor_count"] == 3


def test_lonely_sensor_gets_zeros():
    features = spatial_features([summary("alone")])
    assert features["alone"] == dict.fromkeys(SPATIAL_KEYS, 0.0)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/preprocessing/test_spatial.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'guardian_layer.preprocessing.spatial'`

- [ ] **Step 3: Write the module**

Create `src/guardian_layer/preprocessing/spatial.py`:

```python
"""Spatial deltas: how far each sensor sits from its same-cluster neighbours."""

import math
from dataclasses import dataclass

from guardian_layer.preprocessing.messages import Message, metadata_field

SPATIAL_KEYS = ("spatial_delta_mean", "spatial_delta_last", "neighbor_count")
NEIGHBORS = 5  # k nearest, from the report's k-NN (k = 5)
EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class SensorSummary:
    """What the spatial step needs from one sensor's normalized window."""

    sensor_id: str
    cluster: str
    lat: float | None
    lon: float | None
    mean: float
    last: float


def location(messages: list[Message]) -> tuple[float | None, float | None]:
    """First lat/lon pair found in the sensor's messages."""
    for message in messages:
        lat = metadata_field(message, "lat")
        lon = metadata_field(message, "lon")
        if lat is not None and lon is not None:
            return float(lat), float(lon)
    return None, None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def neighbors(
    sensor: SensorSummary, sensors: list[SensorSummary]
) -> list[SensorSummary]:
    """5 nearest located same-cluster sensors, else the whole cluster."""
    peers = [
        peer
        for peer in sensors
        if peer.cluster == sensor.cluster and peer.sensor_id != sensor.sensor_id
    ]
    if sensor.lat is None or sensor.lon is None:
        return peers
    by_distance = sorted(
        (haversine_km(sensor.lat, sensor.lon, peer.lat, peer.lon), index, peer)
        for index, peer in enumerate(peers)
        if peer.lat is not None and peer.lon is not None
    )
    if not by_distance:
        return peers
    return [peer for _, _, peer in by_distance[:NEIGHBORS]]


# ponytail: O(n^2) over sensors per window; index by cluster if windows grow large
def spatial_features(sensors: list[SensorSummary]) -> dict[str, dict[str, float]]:
    """Delta of each sensor's mean and last value against its neighbours' average."""
    result = {}
    for sensor in sensors:
        peers = neighbors(sensor, sensors)
        if not peers:
            result[sensor.sensor_id] = dict.fromkeys(SPATIAL_KEYS, 0.0)
            continue
        result[sensor.sensor_id] = {
            "spatial_delta_mean": sensor.mean - sum(p.mean for p in peers) / len(peers),
            "spatial_delta_last": sensor.last - sum(p.last for p in peers) / len(peers),
            "neighbor_count": float(len(peers)),
        }
    return result
```

Note: `neighbors` sorts `(distance, index, peer)` tuples; the index breaks distance ties so the frozen dataclasses are never compared.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests -v`
Expected: 47 passed

- [ ] **Step 5: Lint, format-check, type-check**

Run: `uv run ruff check . && uv run ruff format --check src/guardian_layer/preprocessing tests/preprocessing && uv run mypy .`
Expected: all clean

- [ ] **Step 6: Commit**

```bash
git add src/guardian_layer/preprocessing/spatial.py tests/preprocessing/test_spatial.py
git commit -m "feat: compute spatial deltas against nearest same-cluster sensors (#9)"
```

---

### Task 5: Preprocessor entry point

**Files:**
- Create: `src/guardian_layer/preprocessing/preprocessor.py`
- Modify: `src/guardian_layer/preprocessing/__init__.py` (replace whole file)
- Create (tests): `tests/preprocessing/test_preprocessor.py`

**Interfaces:**
- Consumes: everything from Tasks 1–4 (exact names above); `mocks.telemetry_generator.generate(seed, sensors, duration, ...)` from `main` in one test.
- Produces:
  - `preprocessor.DEFAULT_METHOD = "haar"` (placeholder until the research picks the winner — the user decides whether to change it)
  - `preprocessor.feature_keys(method: str = DEFAULT_METHOD) -> tuple[str, ...]` = `(*VALUE_KEYS, *COUNTER_KEYS, *METHOD_KEYS[method], *SPATIAL_KEYS)`
  - `preprocessor.Preprocessor(method: str = DEFAULT_METHOD)` with `.method` and `.process(window: list[Message]) -> dict[str, dict[str, float]]`; unknown method → `ValueError`
  - `guardian_layer.preprocessing` exports `DEFAULT_METHOD`, `Preprocessor`, `feature_keys`

- [ ] **Step 1: Write the failing tests**

Create `tests/preprocessing/test_preprocessor.py`:

```python
import sys
from pathlib import Path

import pytest
from message_factory import make_message

from guardian_layer.preprocessing import DEFAULT_METHOD, Preprocessor, feature_keys

# mocks/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mocks.telemetry_generator import generate  # noqa: E402


def test_every_sensor_of_a_generated_window_gets_every_feature():
    telemetry, _ = generate(seed=1, sensors=8, duration=20)
    features = Preprocessor().process(telemetry)
    assert set(features) == {message["sensor_id"] for message in telemetry}
    for sensor_features in features.values():
        assert tuple(sensor_features) == feature_keys(DEFAULT_METHOD)


@pytest.mark.parametrize("method", ["none", "fft", "haar"])
def test_method_selects_the_decoupling_keys(method):
    window = [make_message(second=s, value=10.0 + s) for s in range(8)]
    features = Preprocessor(method).process(window)
    assert tuple(features["water_level-01"]) == feature_keys(method)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        Preprocessor("magic")


def test_duplicates_are_counted_not_double_used():
    first = make_message(second=0, value=10.0)
    window = [first, make_message(second=1, value=20.0), dict(first)]
    features = Preprocessor().process(window)["water_level-01"]
    assert features["duplicate_count"] == 1
    assert features["sample_count"] == 2


def test_message_without_metadata_still_gets_features():
    window = [
        make_message("bare", value=v, second=s, with_metadata=False)
        for s, v in enumerate([1.0, 2.0, 3.0, 4.0])
    ]
    features = Preprocessor().process(window)["bare"]
    assert features["has_range"] == 0.0  # z-scored
    assert features["replay_count"] == 0.0
    assert features["neighbor_count"] == 0.0


def test_spoofed_sensor_has_the_largest_spatial_delta():
    window = []
    for i in range(4):
        value = 80.0 if i == 0 else 50.0
        for second in range(5):
            window.append(
                make_message(
                    f"water_level-0{i}",
                    value=value,
                    second=second,
                    lat=36.79 + i / 1000,
                )
            )
    features = Preprocessor().process(window)
    deltas = {sid: abs(f["spatial_delta_mean"]) for sid, f in features.items()}
    assert max(deltas, key=deltas.__getitem__) == "water_level-00"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/preprocessing/test_preprocessor.py -v`
Expected: collection error `ImportError: cannot import name 'DEFAULT_METHOD' from 'guardian_layer.preprocessing'`

- [ ] **Step 3: Write the module and the exports**

Create `src/guardian_layer/preprocessing/preprocessor.py`:

```python
"""Chain dedup, normalization, features, decoupling and spatial deltas per window."""

from guardian_layer.preprocessing.decoupling import METHOD_KEYS, decompose
from guardian_layer.preprocessing.deduplication import COUNTER_KEYS, deduplicate
from guardian_layer.preprocessing.features import (
    VALUE_KEYS,
    find_range,
    normalize,
    resample,
    sensor_series,
    value_features,
)
from guardian_layer.preprocessing.messages import Message, cluster_key
from guardian_layer.preprocessing.spatial import (
    SPATIAL_KEYS,
    SensorSummary,
    location,
    spatial_features,
)

DEFAULT_METHOD = "haar"  # placeholder until research/decoupling picks the winner


def feature_keys(method: str = DEFAULT_METHOD) -> tuple[str, ...]:
    """Every key Preprocessor.process returns per sensor, in a fixed order."""
    return (*VALUE_KEYS, *COUNTER_KEYS, *METHOD_KEYS[method], *SPATIAL_KEYS)


class Preprocessor:
    """Turn one 20 s window of messages into features per sensor.

    Will implement the Dev team's pre_processing interface once it is merged.
    """

    def __init__(self, method: str = DEFAULT_METHOD) -> None:
        if method not in METHOD_KEYS:
            raise ValueError(f"unknown decoupling method: {method}")
        self.method = method

    def process(self, window: list[Message]) -> dict[str, dict[str, float]]:
        """Map each sensor_id in the window to its features (keys: feature_keys)."""
        unique, counters = deduplicate(window)
        by_sensor: dict[str, list[Message]] = {}
        by_cluster: dict[str, list[Message]] = {}
        for message in unique:
            by_sensor.setdefault(message["sensor_id"], []).append(message)
            by_cluster.setdefault(cluster_key(message), []).append(message)

        features: dict[str, dict[str, float]] = {}
        summaries = []
        for sensor_id, messages in by_sensor.items():
            cluster = cluster_key(messages[0])
            value_range = find_range(messages, by_cluster[cluster])
            times, raw = sensor_series(messages)
            values = normalize(raw, value_range)
            features[sensor_id] = {
                **value_features(times, values, value_range is not None),
                **counters[sensor_id],
                **decompose(resample(times, values), self.method),
            }
            lat, lon = location(messages)
            summaries.append(
                SensorSummary(
                    sensor_id,
                    cluster,
                    lat,
                    lon,
                    float(values.mean()),
                    float(values[-1]),
                )
            )
        for sensor_id, spatial in spatial_features(summaries).items():
            features[sensor_id].update(spatial)
        return features
```

Replace `src/guardian_layer/preprocessing/__init__.py` with:

```python
"""Preprocessing for #9: dedup, decoupling and features per 20 s window."""

from guardian_layer.preprocessing.preprocessor import (
    DEFAULT_METHOD,
    Preprocessor,
    feature_keys,
)

__all__ = ["DEFAULT_METHOD", "Preprocessor", "feature_keys"]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests -v`
Expected: 55 passed

- [ ] **Step 5: Lint, format-check, type-check**

Run: `uv run ruff check . && uv run ruff format --check src/guardian_layer/preprocessing tests/preprocessing && uv run mypy .`
Expected: all clean

- [ ] **Step 6: Commit**

```bash
git add src/guardian_layer/preprocessing tests/preprocessing/test_preprocessor.py
git commit -m "feat: add Preprocessor chaining dedup, features, decoupling and spatial deltas (#9)"
```

---

### Task 6: Decoupling research — compare methods and argue for one

**Files:**
- Modify: `pyproject.toml` + `uv.lock` (only via `uv add --dev scikit-learn`)
- Create: `research/__init__.py`, `research/common.py`, `research/decoupling/compare.py`, `research/decoupling/results.md`

**Interfaces:**
- Consumes: `guardian_layer.preprocessing.Preprocessor`, `feature_keys`; `mocks.telemetry_generator.LABELS`, `generate`.
- Produces (`research/common.py`, used by Task 7): `WINDOW_SECONDS = 20`, `SLIDE_SECONDS = 10`, `TRAIN_SEEDS = (1, 2, 3)`, `TEST_SEEDS = (4, 5)`, `ANOMALY_RATE = 0.005`, `ANOMALY_KINDS`, `labelled_windows(seed, duration=600)`, `feature_matrix(seeds, method) -> (matrix, labels, types, ms_per_window)`, `is_anomalous(labels)`, `report(labels, scores, predicted) -> dict[str, float]`, `markdown_table(rows) -> str`.

- [ ] **Step 1: Add scikit-learn as a dev dependency**

Run: `uv add --dev scikit-learn`
Expected: `[dependency-groups] dev` gains `"scikit-learn>=..."`, `uv.lock` updates. Nothing else in `pyproject.toml` changes.

- [ ] **Step 2: Write the shared research module**

Create `research/__init__.py` (needed so mypy sees `research/common.py` under one module name):

```python
"""Research scripts for #9 (decoupling methods, general model)."""
```

Create `research/common.py`:

```python
"""Shared helpers for the #9 research scripts: labelled feature windows and metrics.

Data comes from the synthetic generator (mocks/telemetry_generator.py). Its normal
signal is a pure sine wave, so every result here must be rechecked on real data.
"""

import sys
from bisect import bisect_left
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (  # type: ignore[import-untyped]
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

# mocks/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardian_layer.preprocessing import Preprocessor, feature_keys  # noqa: E402
from mocks.telemetry_generator import LABELS, generate  # noqa: E402

WINDOW_SECONDS = 20
SLIDE_SECONDS = 10
TRAIN_SEEDS = (1, 2, 3)
TEST_SEEDS = (4, 5)
# the generator default (0.05 per reading) makes ~2/3 of 20 s windows anomalous;
# 0.005 keeps anomalies the minority (~10-15% of sensor-windows)
ANOMALY_RATE = 0.005
ANOMALY_KINDS = tuple(label for label in LABELS if label != "normal")

Window = tuple[list[dict[str, Any]], dict[str, set[str]]]


def labelled_windows(seed: int, duration: int = 600) -> list[Window]:
    """20 s windows sliding by 10 s, each with the anomaly labels of every sensor.

    A line "arrives" at the latest timestamp seen so far, so replayed messages (old
    timestamps) land in the window where they were actually received.
    """
    telemetry, labels = generate(
        seed=seed, sensors=20, duration=duration, anomaly_rate=ANOMALY_RATE
    )
    start = datetime.fromisoformat(telemetry[0]["timestamp"])
    arrivals: list[float] = []
    for message in telemetry:
        at = (datetime.fromisoformat(message["timestamp"]) - start).total_seconds()
        arrivals.append(max(at, arrivals[-1]) if arrivals else at)

    windows = []
    for begin in range(0, duration - WINDOW_SECONDS + 1, SLIDE_SECONDS):
        first = bisect_left(arrivals, begin)
        last = bisect_left(arrivals, begin + WINDOW_SECONDS)
        sensor_labels: dict[str, set[str]] = {}
        for row in labels[first:last]:
            kinds = sensor_labels.setdefault(row["sensor_id"], set())
            if row["label"] != "normal":
                kinds.add(row["label"])
        windows.append((telemetry[first:last], sensor_labels))
    return windows


def feature_matrix(
    seeds: tuple[int, ...], method: str
) -> tuple[npt.NDArray[np.float64], list[set[str]], list[str], float]:
    """Features (one row per sensor-window), their labels, sensor types, ms/window."""
    preprocessor = Preprocessor(method)
    keys = feature_keys(method)
    rows, labels, types = [], [], []
    elapsed, count = 0.0, 0
    for seed in seeds:
        for messages, sensor_labels in labelled_windows(seed):
            began = perf_counter()
            features = preprocessor.process(messages)
            elapsed += perf_counter() - began
            count += 1
            for sensor_id, values in features.items():
                rows.append([values[key] for key in keys])
                labels.append(sensor_labels.get(sensor_id, set()))
                types.append(sensor_id.rsplit("-", 1)[0])  # generator ids: <type>-NN
    return np.array(rows), labels, types, 1000 * elapsed / count


def is_anomalous(labels: list[set[str]]) -> npt.NDArray[np.bool_]:
    return np.array([bool(kinds) for kinds in labels])


def report(
    labels: list[set[str]],
    scores: npt.NDArray[np.float64],
    predicted: npt.NDArray[np.bool_],
) -> dict[str, float]:
    """Precision/recall/F1/PR-AUC overall, plus recall per anomaly kind."""
    truth = is_anomalous(labels)
    result = {
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
        "pr_auc": average_precision_score(truth, scores),
    }
    for kind in ANOMALY_KINDS:
        hit = np.array([kind in kinds for kinds in labels])
        result[f"recall_{kind}"] = float(predicted[hit].mean()) if hit.any() else 0.0
    return {name: float(value) for name, value in result.items()}


def markdown_table(rows: dict[str, dict[str, float]]) -> str:
    """Rows of named metrics as a markdown table (3 decimals)."""
    columns = list(next(iter(rows.values())))
    lines = [
        "| | " + " | ".join(columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for name, metrics in rows.items():
        cells = " | ".join(f"{metrics[column]:.3f}" for column in columns)
        lines.append(f"| {name} | {cells} |")
    return "\n".join(lines)
```

Why `ANOMALY_RATE = 0.005`: at the generator default (0.05 per reading) about 68% of 20 s sensor-windows contain an anomaly, so "anomaly" becomes the majority class and Isolation Forest rejects the contamination value (it must be ≤ 0.5). At 0.005, about 10% of sensor-windows are anomalous.

- [ ] **Step 3: Write the comparison script**

Create `research/decoupling/compare.py`:

```python
"""Compare signal decoupling methods (none / fft / haar) for anomaly detection.

Same Isolation Forest, same windows, only the decoupling features change.
Run: uv run python research/decoupling/compare.py
"""

import sys
from pathlib import Path

from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.common import (  # noqa: E402
    TEST_SEEDS,
    TRAIN_SEEDS,
    feature_matrix,
    is_anomalous,
    markdown_table,
    report,
)

METHODS = ("none", "fft", "haar")


def main() -> None:
    rows = {}
    for method in METHODS:
        train, train_labels, _, _ = feature_matrix(TRAIN_SEEDS, method)
        test, test_labels, _, ms_per_window = feature_matrix(TEST_SEEDS, method)
        model = IsolationForest(
            random_state=0, contamination=is_anomalous(train_labels).mean()
        ).fit(train)
        scores = -model.score_samples(test)  # higher = more anomalous
        rows[method] = {
            **report(test_labels, scores, model.predict(test) == -1),
            "ms_per_window": ms_per_window,
        }
    print(markdown_table(rows))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Lint, format-check, type-check, tests**

Run: `uv run ruff check . && uv run ruff format --check research && uv run mypy . && uv run pytest tests -q`
Expected: all clean, 55 passed

- [ ] **Step 5: Run the comparison**

Run: `uv run python research/decoupling/compare.py`
Expected: a markdown table with rows `none`, `fft`, `haar` and columns `precision | recall | f1 | pr_auc | recall_<7 anomaly kinds> | ms_per_window`, in roughly 10–20 s. The controller's prototype run gave approximately: none F1 ≈ 0.95, haar ≈ 0.93, fft ≈ 0.73 — your numbers should be identical (everything is seeded) apart from `ms_per_window`.

- [ ] **Step 6: Write `research/decoupling/results.md`**

Write it from the actual output — do not invent numbers. Required sections:
1. **Question** — which signal decoupling method (the #9 "signal decoupling" step: decompose each sensor's raw signal into components) gives the best anomaly features for one model across all sensor types.
2. **Setup** — generator seeds 1–3 train / 4–5 test, 20 sensors × 600 s per seed, `ANOMALY_RATE = 0.005` (and why, from Step 2), 20 s windows sliding by 10 s, a sensor-window is anomalous if any of its lines is; same Isolation Forest (`random_state=0`, contamination = train anomaly share) for every method; only the decoupling features differ. The command to reproduce.
3. **Results** — the table pasted verbatim.
4. **Argument** — which method to choose and why, using the numbers: overall F1/PR-AUC, per-kind recall (especially `stuck` and `spoofed`, which only the model can catch), and cost (`ms_per_window`). State plainly if decoupling does not beat `none` on this data.
5. **Caveats** — the generator's normal signal is a pure sine wave plus independent noise, which favours simple features; results must be rechecked on real sensor data before the choice is final; test set is two seeds, so small per-kind counts.
6. **Recommendation for `DEFAULT_METHOD`** — say which value the evidence supports. Do NOT change `DEFAULT_METHOD` in code; the user decides.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock research/__init__.py research/common.py research/decoupling
git commit -m "research: compare signal decoupling methods for anomaly features (#9)"
```

---

### Task 7: General-model research — one model for all sensor types

**Files:**
- Create: `research/general_model/explore.py`, `research/general_model/results.md`

**Interfaces:**
- Consumes: `research.common` (Task 6), `guardian_layer.preprocessing.DEFAULT_METHOD`.
- Produces: nothing later tasks use.

- [ ] **Step 1: Write the exploration script**

Create `research/general_model/explore.py`:

```python
"""Explore training ONE anomaly model for all sensor types.

Compares, on the same features:
- one model for all types vs one model per type
- unsupervised Isolation Forest vs supervised gradient boosting (sklearn's
  HistGradientBoostingClassifier, the same family as the report's XGBoost)
- leave-one-type-out: train on 3 types, test on the unseen 4th (generalization)

Run: uv run python research/general_model/explore.py [method]
"""

import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import (  # type: ignore[import-untyped]
    HistGradientBoostingClassifier,
    IsolationForest,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guardian_layer.preprocessing import DEFAULT_METHOD  # noqa: E402
from research.common import (  # noqa: E402
    TEST_SEEDS,
    TRAIN_SEEDS,
    feature_matrix,
    is_anomalous,
    markdown_table,
    report,
)

Matrix = npt.NDArray[np.float64]


def isolation_forest(
    train: Matrix, truth: npt.NDArray[np.bool_], test: Matrix
) -> tuple[Matrix, npt.NDArray[np.bool_]]:
    model = IsolationForest(random_state=0, contamination=truth.mean()).fit(train)
    return -model.score_samples(test), model.predict(test) == -1


def gradient_boosting(
    train: Matrix, truth: npt.NDArray[np.bool_], test: Matrix
) -> tuple[Matrix, npt.NDArray[np.bool_]]:
    model = HistGradientBoostingClassifier(random_state=0).fit(train, truth)
    scores = model.predict_proba(test)[:, 1]
    return scores, scores > 0.5


MODELS = {"isolation_forest": isolation_forest, "gradient_boosting": gradient_boosting}


def main(method: str) -> None:
    train, train_labels, train_types, _ = feature_matrix(TRAIN_SEEDS, method)
    test, test_labels, test_types, _ = feature_matrix(TEST_SEEDS, method)
    truth = is_anomalous(train_labels)
    train_type, test_type = np.array(train_types), np.array(test_types)
    rows = {}
    for name, fit in MODELS.items():
        scores, predicted = fit(train, truth, test)
        rows[f"{name}: one model, all types"] = report(test_labels, scores, predicted)

        scores, predicted = np.zeros(len(test)), np.zeros(len(test), dtype=bool)
        for kind in sorted(set(train_types)):
            pick, use = train_type == kind, test_type == kind
            scores[use], predicted[use] = fit(train[pick], truth[pick], test[use])
        rows[f"{name}: one model per type"] = report(test_labels, scores, predicted)

        scores, predicted = np.zeros(len(test)), np.zeros(len(test), dtype=bool)
        for kind in sorted(set(train_types)):
            pick, use = train_type != kind, test_type == kind
            scores[use], predicted[use] = fit(train[pick], truth[pick], test[use])
        rows[f"{name}: unseen type"] = report(test_labels, scores, predicted)
    print(f"decoupling method: {method}\n")
    print(markdown_table(rows))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_METHOD)
```

- [ ] **Step 2: Lint, format-check, type-check, tests**

Run: `uv run ruff check . && uv run ruff format --check research && uv run mypy . && uv run pytest tests -q`
Expected: all clean, 55 passed

- [ ] **Step 3: Run the exploration**

Run: `uv run python research/general_model/explore.py` (uses `DEFAULT_METHOD`); if `research/decoupling/results.md` recommends a different method, also run `uv run python research/general_model/explore.py <that method>`.
Expected: `decoupling method: <method>` then a table with 6 rows — `isolation_forest` and `gradient_boosting`, each as `one model, all types`, `one model per type`, `unseen type` — in roughly 20 s. Prototype run (haar): gradient boosting one-model F1 ≈ 0.96, per-type ≈ 0.70; Isolation Forest one-model ≈ 0.93, per-type ≈ 0.94, unseen type ≈ 0.92.

- [ ] **Step 4: Write `research/general_model/results.md`**

Write it from the actual output — do not invent numbers. Required sections:
1. **Question** — can ONE model serve all sensor types (the lead's "general purpose model"), and how should it be trained?
2. **Setup** — same data and windows as `research/decoupling/results.md`; decoupling method used; the three training setups (all types together; one model per type; leave-one-type-out = train on 3 types, test on the unseen 4th); the two models (Isolation Forest, unsupervised; `HistGradientBoostingClassifier`, supervised gradient boosting from scikit-learn — same family as the report's XGBoost, chosen to avoid adding the `xgboost` package). The command(s) to reproduce.
3. **Results** — the table(s) pasted verbatim.
4. **Argument** — does one model lose accuracy vs per-type models? Does it generalize to an unseen type (what the normalized features buy)? Supervised vs unsupervised trade-off: supervised needs labelled anomalies, which real deployments rarely have; unsupervised needs none.
5. **Next steps not run here** — a reasoned short list, no code: time-series foundation models (e.g. Chronos, TimesFM, MOMENT) used as feature extractors or zero-shot detectors; self-supervised pretraining (e.g. an autoencoder or masked-reconstruction model on unlabelled telemetry, anomaly = high reconstruction error). For each: what it would add, what it costs (dependencies, compute, latency per window), and when it becomes worth trying (real data available, current features plateau).
6. **Caveats** — synthetic sine-wave data; two test seeds; results must be rechecked on real data.

- [ ] **Step 5: Commit**

```bash
git add research/general_model
git commit -m "research: explore one anomaly model for all sensor types (#9)"
```

- [ ] **Step 6: Stop and report**

Report both results files' recommendations to the user. Do NOT push or open a PR.
