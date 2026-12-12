# Datasets, fault injection and labelled windows

This page covers the offline side of the AI code: reading real sensor datasets into one common shape, injecting labelled faults into them, and cutting them into feature rows a model can train on.

Code: `src/guardian_layer/ai/dataset_factory.py`, `src/guardian_layer/ai/interface/dataset_interface.py`, `src/guardian_layer/ai/datasets/`.
Config: `config/datasets.yaml`, read by `src/guardian_layer/utils/dataset_config.py`.

The datasets themselves are not in the repository. They live in a shared folder next to it (`../datasets` by default, see [Configuration](#configuration)).

## LabeledReading

Every loader yields `LabeledReading` objects (`utils/schema.py`):

| Field | Type | Meaning |
|---|---|---|
| `sensor` | `Sensor` | the reading, in the same shape as live telemetry |
| `label` | `Anomalies \| None` | the fault the source itself flags for this reading. `None` means the source flags nothing (normal) |
| `event` | `bool` | `True` inside a real-world event window (a NAB incident, a flood day). Not a fault: the label stays `None` |

`to_readings` (below) builds every loader's `Sensor` the same way:

- `sensor_id` is `"<source>:<station>:<kind>"`, for example `intel_lab:1:temperature`.
- `cluster_id` is `"<source>:<kind>"`, so one source's sensors of one kind share a cluster.
- `metadata.type` is the kind, `metadata.packet_order` counts from 1 per sensor, and `metadata.lat` / `metadata.lon` are set when the source has coordinates.

Building a `Sensor` runs `SensorValidator`. A row that live telemetry would reject raises `ValueError` in the loader too, so loaders filter bad values (with `parse_float`) before building readings.

## DatasetInterface

`DatasetInterface` (`ai/interface/dataset_interface.py`) is the abstract base of every loader.

| Member | Signature | Behaviour |
|---|---|---|
| constructor | `__init__(settings: DatasetSettings \| None = None)` | Keeps `settings`. With `None`, it reads `config/datasets.yaml` once through `get_dataset_settings()`. It opens no dataset file. |
| `load` | `load() -> Iterator[LabeledReading]` | Abstract. Reads the source and yields its readings in time order. |

## DatasetFactory

`DatasetFactory` (`ai/dataset_factory.py`) is a registry of loaders by name. Adding a source is one new module. The factory itself doesn't change.

| Member | Signature | Behaviour |
|---|---|---|
| `registry` | `ClassVar[dict[str, type[DatasetInterface]]]` | name → loader class |
| constructor | `__init__(settings: DatasetSettings \| None = None)` | Keeps `settings` and passes it to every loader it builds. `None` lets each loader read the shared settings. |
| `register` | `@classmethod register(name: str)`, a class decorator | Adds the class under `name`. Registering a different class under a taken name raises `ValueError("dataset already registered: <name>")`. The same class again (a module reload, for example Jupyter autoreload) replaces it. |
| `names` | `@classmethod names() -> list[str]` | Every registered name, sorted. |
| `create` | `create(name: str) -> DatasetInterface` | The named loader, built with this factory's settings. An unknown name raises `ValueError("unknown dataset: <name>")`. |
| `load` | `load(name: str) -> Iterator[LabeledReading]` | Same as `create(name).load()`. |

The loader modules import `dataset_factory` to register themselves. The factory imports `guardian_layer.ai.datasets` only when it's first needed (in `names` and `create`), so there's no import cycle.

```python
from guardian_layer.ai.dataset_factory import DatasetFactory

print(len(DatasetFactory.names()))  # 21
```

## Loaders

There are 20 loader modules and 21 registered names: `grid_frequency.py` registers a second name for its 100 ms recordings. Each class subclasses `DatasetInterface` and reads its own block of `config/datasets.yaml` through `self.settings.<name>`.

"Source labels" says what the source itself marks, before any fault is injected.

| Name | Class | Module | Domain | What it reads | Source labels |
|---|---|---|---|---|---|
| `array_of_things` | `ArrayOfThings` | `array_of_things.py` | air and weather | Array of Things, Chicago 2018-2019: street-pole nodes with many small sensors. 33 GB of gzip, streamed in time order. | none |
| `beijing` | `Beijing` | `beijing.py` | air and weather | Beijing multi-site air quality (UCI): 12 stations, hourly, 2013-2017. Pollutants and weather. | none |
| `bellinge` | `Bellinge` | `bellinge.py` | flooding | Bellinge (Odense) urban drainage: cleaned water depth, pump flow and rain gauges. | `flag_labels`: `outbound` → `out_of_range`, `frozen` / `frozen_high` / `outlier` → `sensor_malfunction` |
| `chicago_beach` | `ChicagoBeach` | `chicago_beach.py` | air and weather | Chicago Park District beach weather stations. Sorted in memory. | `sensor_malfunction` when the station's battery is below `battery_min` |
| `emergency_calls` | `EmergencyCalls` | `emergency_calls.py` | flooding | Emergency calls during two real floods (NYC EMS and New Orleans, Hurricane Ida 2021), counted per zone per minute. | `event=True` on the flood days |
| `ett` | `Ett` | `ett.py` | power | ETT electricity transformer loads, every 15 minutes. | none |
| `grid_frequency` | `GridFrequency` | `grid_frequency.py` | power | Power grid frequency deviation from 50/60 Hz, one file per campaign, 1 s. Streamed. | none |
| `grid_frequency_100ms` | `GridFrequency100ms` | `grid_frequency.py` | power | The four 100 ms grid frequency recordings. A subclass of `GridFrequency` with its own settings block, so it keeps its 0.1 s period. | none |
| `intel_lab` | `IntelLab` | `intel_lab.py` | baseline | Intel Berkeley Lab: temperature, humidity and light from 54 motes (2004). Carries `lower_range` / `upper_range` in metadata. | `sensor_malfunction` when the mote's voltage is below `voltage_min` |
| `jena` | `Jena` | `jena.py` | air and weather | Jena weather station (Max Planck Institute roof), every 10 minutes, 2023-2024. | none |
| `melbourne` | `Melbourne` | `melbourne.py` | air and weather | City of Melbourne microclimate sensors. Sorted in memory. A second packet in the same second is dropped. | none |
| `nab` | `Nab` | `nab.py` | traffic | NAB: Minneapolis traffic detectors and an office thermometer. | `event=True` inside NAB's windows |
| `noaa_tides` | `NoaaTides` | `noaa.py` | flooding | NOAA CO-OPS tide stations: water level and weather products, 6-minute data. | `flag_labels`: `X` / `N` / `L` → `out_of_range`, `R` / `F` → `sensor_malfunction`; no flag is set in our files, so the screening covers it, preliminary readings included |
| `sensor_community` | `SensorCommunity` | `sensor_community.py` | air and weather | Sensor.Community citizen sensors. The sensor model is part of the kind (`bme280_temperature`). | none |
| `traffic_speeds` | `TrafficSpeeds` | `traffic_speeds.py` | traffic | Chicago bus-GPS region speeds and NYC DOT link speeds. Sorted in memory. | none |
| `uci_air_quality` | `UciAirQuality` | `uci_air_quality.py` | air and weather | UCI Air Quality roadside multisensor, hourly, 2004-2005. `-200` is a missing value. | none |
| `uci_household` | `UciHousehold` | `uci_household.py` | power | UCI household electric power, one house, every minute, 2006-2010. `?` is a missing value. | none |
| `uci_load` | `UciLoad` | `uci_load.py` | power | UCI ElectricityLoadDiagrams: 370 Portuguese meters, 15-minute load. About 52 million readings, streamed. | none |
| `uk_flood` | `UkFlood` | `uk_flood.py` | flooding | UK Environment Agency river level and rainfall. Sorted in memory. | none |
| `uk_traffic` | `UkTraffic` | `uk_traffic.py` | traffic | UK motorway traffic counts and speeds (WebTRIS), one JSON file per site. | none |
| `usgs` | `Usgs` | `usgs.py` | flooding | USGS river sites: water quality sondes and gage height (`.rdb`). | none |

Each loader's docstring and its block in `config/datasets.yaml` list the columns it reads and the ones it skips, with the reason (`skipped:`).

## Shared helpers

`ai/datasets/common.py` holds the helpers every loader uses.

| Function | Signature | Behaviour |
|---|---|---|
| `dataset_path` | `dataset_path(settings: DatasetSettings, *parts: str) -> Path` | `<project root>/<settings.root>/<parts>`. An absolute `root` replaces the project root. Raises `FileNotFoundError` if the file isn't there. |
| `open_archive` | `open_archive(path: Path, *members: str) -> zipfile.ZipFile` | The zip at `path`, or a zip nested inside it through `members`. A nested zip is held in memory. |
| `zip_names` | `zip_names(path: Path, *members: str) -> list[str]` | Member files of a (nested) zip, sorted, without folders or `__MACOSX/` entries. |
| `open_text` | `open_text(path: Path, *members: str, encoding: str = "utf-8-sig") -> TextIO` | A text stream of a plain, `.gz` or zipped file. Bad bytes are replaced. `members` is the path inside the zips. |
| `to_readings` | `to_readings(source: str, rows: Iterable[DatasetRow], sort: bool = False) -> Iterator[LabeledReading]` | Turns parsed `DatasetRow`s into readings (ids as described in [LabeledReading](#labeledreading)). `sort=True` orders rows by `(timestamp, station, kind)` first. A row not later than its sensor's last one is dropped, and the count is logged as a warning. |
| `to_utc` | `to_utc(text: str, fmt: str \| None = None) -> datetime` | An aware UTC time. ISO 8601 when `fmt` is `None`. A naive time is read as UTC. |
| `in_sampled_block` | `in_sampled_block(epoch_seconds: float, every_hours: int, block_hours: int) -> bool` | `True` in the first `block_hours` of each `every_hours` cycle. |
| `sampled_lines` | `sampled_lines(lines: Iterable[str], every_hours: int, block_hours: int, hour_format: str) -> Iterator[str]` | Keeps the lines whose first 13 characters (an hour) fall in a sampled block, so dropped lines are never parsed as CSV. A prefix that doesn't parse is kept. |
| `parse_float` | `parse_float(text: str, missing: Collection[str] = ()) -> float \| None` | The number, or `None` for empty, non-numeric, NaN, inf or a listed sentinel. A numeric sentinel matches by value (`"-200"` also catches `-200.0`). |

`DatasetRow` (`utils/schema.py`) is one parsed value before it becomes a reading: `timestamp`, `station`, `kind`, `unit`, `value`, and the optional `lat`, `lon`, `label` (default `None`) and `event` (default `False`).

## Fault injection

The real datasets have few labelled faults, so the training data gets faults injected into clean windows. The sizes are multiples of each sensor's normal spread (the median standard deviation inside one of its clean training windows), so a fault means the same thing for any sensor. A sensor with few clean training windows uses its type's spread. A faulted reading moves in whole steps of its sensor (the smallest change the sensor reports).

### Fault kinds

`ai/datasets/fault.py` has one function per kind. Each takes a `FaultContext` and returns a faulty copy of one fault's readings: one window of them, or several for a kind with a duration. `FAULT_REGISTRY: dict[str, FaultHandler]` maps the kind name to its function.

`FaultContext` (`utils/schema.py`) holds `values` (the fault's readings), `rng` (a `numpy.random.Generator`), `settings` (`FaultSettings`), `spread` (the sensor's normal spread), `sign` (+1 or -1, drawn before the function runs), `value_range` (`(low, high)`) and `elapsed` (per reading, the windows since the fault began).

| Kind | Function | What it does | Settings it reads |
|---|---|---|---|
| `stuck` | `apply_stuck` | Frozen at its first reading | none |
| `spike` | `apply_spike` | 1 to `spike_count_max` readings jump by `spike_spreads` × spread | `spike_count_max`, `spike_spreads` |
| `drift` | `apply_drift` | An offset that grows by `drift_spreads` × spread every window | `drift_spreads` |
| `noise` | `apply_noise` | Extra Gaussian jitter of `noise_spreads` × spread | `noise_spreads` |
| `oscillation` | `apply_oscillation` | A sine added on top, period `period_readings` readings | `oscillation_spreads`, `period_readings` |
| `spoof` | `apply_spoof` | The whole window shifted by `spoof_spreads` × spread. Neighbours stay unchanged. | `spoof_spreads` |
| `sine` | `apply_sine` | Replaced by a noise-free sine around the window mean | `sine_spreads`, `period_readings` |
| `ramp` | `apply_ramp` | Replaced by a perfect straight line around the mean | `ramp_spreads` |
| `pattern` | `apply_pattern` | Replaced by a short random motif (`pattern_values` long), repeated | `pattern_values`, `pattern_spreads` |
| `uniform` | `apply_uniform` | Replaced by random values over the type's whole `value_range` | none |

The first six are sensor faults (`fault_kinds`). The last four are fabricated signals that aren't sensor data at all (`fabricated_kinds`).

A kind listed in `durations` starts at any reading of its first window and runs on into the sensor's next windows. The other kinds fault one whole window.

### Visibility checks

`ai/datasets/visibility.py` has one check per kind (`VISIBILITY_REGISTRY`): does the fault show in this window? `is_visible(kind, before, after, spread, settings) -> bool` compares the window with and without its fault, at the limits in `injection.visibility`. A window where its part of a fault shows gets the label. A window where it doesn't show is left out of the table: it's neither clean nor faulty.

### FaultInjector

`FaultInjector` (`ai/datasets/injection.py`):

| Member | Signature | Behaviour |
|---|---|---|
| constructor | `__init__(settings: InjectionSettings \| None = None)` | `None` uses `get_dataset_settings().injection`. |
| `apply_fault` | `apply_fault(values: FloatArray, elapsed: FloatArray, kind: str, scale: SensorScale, rng: np.random.Generator) -> FloatArray` | A faulty copy of one fault's readings, `elapsed` windows into it. `SensorScale` holds the sensor's `spread`, `value_range` and `step`. Draws the sign, calls the kind's function, then rounds each change to whole steps. An unknown kind raises `ValueError("unknown fault kind: <kind>")`. Fabricated kinds are clipped to `value_range`. |
| `inject` | `inject(values: FloatArray, targets: FaultTargets, rng: np.random.Generator, kinds: tuple[str, ...]) -> InjectedFaults` | Faults `inject_share` of the targets in a copy of `values`, each kind the same number of training windows and of test ones. Returns the copy, one kind per target (`""` for a clean one) and which targets hold a fault that doesn't show. With empty `kinds` it draws nothing. A kind that can't reach its share logs a warning. |
| `within_window_spreads` | `within_window_spreads(windows: dict[str, list[FloatArray]], min_samples: int) -> dict[str, float]` | Per key (a type or a sensor), the median standard deviation inside one window. Windows with fewer than `min_samples` readings or a std of 0 are skipped. A key with no usable window gets 0.0 and a warning. |

The same seed gives the same faults.

```python
import numpy as np
from guardian_layer.ai.datasets.injection import FaultInjector
from guardian_layer.utils.schema import SensorScale

values = np.array([20.0, 20.1, 19.9, 20.2, 20.0, 19.8])
faulty = FaultInjector().apply_fault(
    values,
    elapsed=np.zeros(6),
    kind="spike",
    scale=SensorScale(spread=0.15, value_range=(0.0, 50.0)),
    rng=np.random.default_rng(0),
)
print(faulty - values)  # zeros except the spiked readings
```

## CleanScreen

`CleanScreen` (`ai/datasets/screening.py`) finds the real faults in windows that the source doesn't mark, so that they aren't labelled clean. It runs four QARTOD tests from `ioos_qc`, with the limits in [`screening`](#screening-screeningsettings):

| Test | A reading fails when |
|---|---|
| `gross_range` | the sensor can't give that value |
| `spike` | it jumps and comes straight back |
| `rate_of_change` | it jumps from the reading before it |
| `flat_line` | the value hasn't changed for too long |

`CleanScreen(settings)(data, groups, spreads)` returns which clean windows hold a failed reading. `window_flags` gives each test's worst flag per window. The sources in `labelled_sources` mark their own faults and aren't screened. `ioos_qc` is in the `research` dependency group, so only the research tables use it.

## LabelledWindows

`LabelledWindows` (`ai/datasets/windows.py`) turns any loader's readings into a `WindowDataset`: one feature row per sensor-window, with injected faults and their labels. It's the bridge between the loaders above and the model in [inference.md](inference.md#baselinemodel).

```python
LabelledWindows(
    settings: DatasetSettings | None = None,
    method: str | None = None,          # decomposition method, passed to PreProcess
    injector: FaultInjector | None = None,
    preprocessor: PreProcess | None = None,
    decompose: Decompose | None = None,
    min_samples: int | None = None,      # default: Decompose settings' min_samples
    screen: Screen | None = None,        # e.g. CleanScreen(); None screens nothing
)
```

It has two public steps:

1. **`read(source: str, readings: Iterable[LabeledReading]) -> SourceReadings`**: slow, run once per source. It reads the stream into numpy columns on the source's sample-period time grid.
   - `check_source` takes the period from `injection.sample_seconds`. A source missing there raises `ValueError`.
   - `collect` gathers the readings. A source listed in `sample_every_hours` keeps only one `block_hours` block in each `every_hours`, and drops readings whose type matches `skipped_types` for that source during collection.
   - `drop_skipped` drops sensors whose type matches `skipped_types` for that source when `finish` is called directly on collected readings.
   - `drop_fast` drops sensors faster than `fast_sensor_share` × the period.
   - `rank_sensors` and `assemble` order the sensors the way the notebook ordered its targets.
2. **`build(data: SourceReadings, seed: int, kinds: tuple[str, ...] | None = None, process: Process = process_window, feature_keys: tuple[str, ...] | None = None) -> WindowDataset`**: fast, run once per seed.
   - `window_groups` cuts the readings into sensor-windows and marks each one as a real fault, an event, clean, or clean with enough readings. Raises `NoEligibleWindows` (a `ValueError`) when no clean sensor-window has `min_samples`+ readings (unless `require_eligible=False`).
   - `time_cuts` sends the earliest `train_share` of windows to training, with one time cut for the whole source. The last `validation_share` of those validates.
   - `screened` runs the `screen`. The windows it finds are neither clean nor faulty, and the table leaves them out.
   - `training_stats` computes the spreads, steps and fallback ranges from clean training windows only.
   - `inject_groups` injects the faults. It's the only step that draws random numbers. No fault crosses a time cut.
   - `window_features` runs `process` on each window and keeps `feature_keys`.

   `kinds` defaults to `fault_kinds` + `fabricated_kinds`. `feature_keys` defaults to `PreProcess.feature_keys()`.

`WindowDataset` (`utils/schema.py`) has one entry per row:

| Field | Meaning |
|---|---|
| `features` | the feature matrix |
| `label` | `True` if an injected kind |
| `kind` | `""`, the injected kind, `"real_fault"` or `"event"` |
| `sensor_type` | the sensor-window's type |
| `real_fault` | the source flagged a fault |
| `event` | inside a real-world event window |
| `source_label` | the source's own label, or `""` |
| `train` | in the training split |
| `late` | in the last part of the training split, which validates |
| `out_of_range` | the window went out of its range |
| `sensor_id` | the sensor |
| `window` | the window index |
| `dataset` | the source name |
| `spreads` | the per-type spreads used (one dict for the whole dataset) |

Module helpers:

- `process_window(preprocessor, decompose, method, window) -> dict[str, dict[str, float]]` is the default `process`. It maps each `sensor_id` in a window to its features: the `feature_keys` first, then the short-window keys. It stands in for the orchestrator until that exists. See [pipelines.md](pipelines.md#preprocess).
- `natural_key(text) -> tuple[str | int, ...]` sorts digit runs as numbers (`"2"` before `"10"`).

## Configuration

`DatasetSettings` (`utils/dataset_config.py`) is a pydantic `BaseSettings` with one field per loader, plus `root`, `injection`, `long_injection` and `screening`. It reads `config/datasets.yaml`, or the file named by the `GUARDIAN_DATASETS_CONFIG` environment variable. It ignores other environment variables, so settings built in a test keep the defaults. `get_dataset_settings()` caches the result. Unknown keys are rejected (`extra="forbid"`).

| Key | Default | Effect |
|---|---|---|
| `root` | `../datasets` | the Parquet copy research reads, relative to the project root or absolute; the export points the loaders at the raw files with `--raw` instead |
| `<loader name>` | per loader | that loader's files, columns, units, missing-value markers, flag labels and skipped columns |

`DatasetSettings.long_window(window_seconds: float) -> DatasetSettings` returns a copy with `long_injection` merged into `injection` and windows of `window_seconds`, for the long-window model.

### `injection` (`InjectionSettings`)

| Key | Default | Effect |
|---|---|---|
| `window_slots` | `20` | time slots per window when `window_seconds` is unset |
| `window_seconds` | `null` | window length in seconds. When set, it replaces `window_slots` with `max(1, round(window_seconds / period))` slots, and readings keep their real spacing. |
| `train_share` | `0.7` | earliest share of eligible windows that train |
| `validation_share` | `0.2` | last share of the training windows, which validates |
| `inject_share` | `0.1` | share of windows that get a fault, split equally between the kinds |
| `fault_kinds` | `[stuck, spike, drift, noise, oscillation, spoof]` | sensor fault kinds, in draw order |
| `fabricated_kinds` | `[sine, ramp, pattern, uniform]` | fabricated-signal kinds |
| `labels` | the five sensor kinds → `sensor_malfunction`, the four fabricated kinds → `not_sensor_data` | kind → `Anomalies` label. `spoof` has no label on purpose: the static check owns `spoofed_data`. |
| `faults` | see below | fault sizes (`FaultSettings`) |
| `durations` | `stuck`, `noise`, `oscillation`: `[20.0, 600.0]` | kind → its shortest and longest fault, in seconds. A kind not listed faults one whole window. |
| `min_spread_windows` | `5` | a sensor with fewer clean training windows than this whose values change uses its type's spread |
| `tries_per_window` | `20` | places tried for each window a kind should fault |
| `visibility` | see below | when a fault shows (`VisibilitySettings`) |
| `sample_seconds` | one entry per source, `0.1` to `3600.0` | measured seconds between one sensor's readings. Every source used by `LabelledWindows` must be listed. |
| `max_readings` | `50000000` | memory cap: only sources above it are sampled in blocks |
| `block_hours` | `2` | hours kept in each sampling block |
| `sample_every_hours` | `array_of_things: 745`, `grid_frequency: 53`, `grid_frequency_100ms: 31` | keep one block in this many hours |
| `fast_sensor_share` | `0.5` | drop a sensor reporting faster than this share of the period |
| `skipped_types` | `array_of_things: ^(ep_\|nc_\|wagman_\|alphasense_opc_n2_(fw\|sampl))` | source → regex of sensor types dropped after reading (works on raw and Parquet alike) |
| `step_seconds` | `null` | seconds per step for fabricated `sine` and `pattern` on sensors faster than this; `null` counts raw readings |

### `injection.faults` (`FaultSettings`)

| Key | Default | Effect |
|---|---|---|
| `spike_count_max` | `3` | most spikes in one window |
| `spike_spreads` | `[5.0, 10.0]` | spike size, in spreads |
| `drift_spreads` | `[3.0, 6.0]` | rise of a drift per window |
| `noise_spreads` | `[1.0, 3.0]` | added noise size |
| `oscillation_spreads` | `[2.0, 4.0]` | oscillation size |
| `period_readings` | `[4.0, 8.0]` | oscillation and sine period, in readings |
| `spoof_spreads` | `[3.0, 6.0]` | spoof offset size |
| `sine_spreads` | `[2.0, 4.0]` | sine size |
| `ramp_spreads` | `[3.0, 6.0]` | ramp size |
| `pattern_values` | `[2, 4]` | motif length, both ends included |
| `pattern_spreads` | `3.0` | motif values lie within this many spreads |

Each `(low, high)` pair is a range: one value is drawn from it per fault.

### `injection.visibility` (`VisibilitySettings`)

| Key | Default | A fault shows when |
|---|---|---|
| `stuck_readings` | `3` | the freeze changed at least this many readings |
| `stuck_share` | `0.25` | and at least this share of them |
| `spike_spreads` | `3.0` | a reading moved by this many spreads |
| `drift_spreads` | `2.0` | the offset rises or falls by this many spreads |
| `noise_ratio` | `1.5` | the standard deviation grew this many times |
| `oscillation_spreads` | `1.0` | the added wave's standard deviation is this many spreads |
| `spoof_spreads` | `2.0` | the mean moved by this many spreads |
| `fabricated_spreads` | `1.0` | the window's root mean square change is this many spreads |

### `long_injection` (`LongInjectionSettings`)

This block holds only what the long-window model changes. Everything else comes from `injection`.

| Key | Default | Effect |
|---|---|---|
| `fault_kinds` | `[stuck, drift]` | Hour-long windows are averaged into buckets, which smooth out spikes, noise and oscillations. Drift and stuck build up over hours. |
| `fabricated_kinds` | `[sine, ramp, pattern, uniform]` | as in `injection` |
| `block_hours` | `96` | four consecutive UTC days per block (~40 days for Array of Things across 10 blocks, holding 3-day faults) |
| `sample_every_hours` | `array_of_things: 1800` | merged into `injection.sample_every_hours` |
| `durations` | `stuck: [21600.0, 259200.0]`, `drift: [43200.0, 259200.0]` | replaces `injection.durations` |
| `step_seconds` | `300.0` | matches `long_window.grid_seconds` so 5-minute bucket averaging does not erase `sine`/`pattern` on fast sensors |

### `screening` (`ScreeningSettings`)

| Key | Default | Effect |
|---|---|---|
| `labelled_sources` | `[intel_lab, bellinge]` | sources that mark their own faults: not screened |
| `gap_slots` | `3` | readings further apart than this many sample periods aren't neighbours |
| `gross_range` | per pattern | `(lowest, highest)` value such a sensor can give, in its unit |
| `spike` | per pattern | `(suspect, fail)` size of a jump there and back, in spreads |
| `rate_of_change` | per pattern | `(suspect, fail)` change between two readings, in spreads |
| `flat_line` | per pattern | `(suspect, fail)` hours at one value |

Each test maps regex patterns to its limits. The first pattern found in a sensor's `source/type` sets its limits. `null`, or no pattern found, means no test.

### `parquet` (`ParquetSettings`)

| Key | Default | Effect |
|---|---|---|
| `chunk_rows` | `5000000` | readings per Parquet part file the export writes; the export holds one chunk in memory, about 350 bytes a reading (1.7 GB at the default), so lower it on a small machine |
| `stream_above_rows` | `50000000` | sources above this row count stream block-by-block rather than materializing all sampled blocks at once |
| `presampled` | `[array_of_things, grid_frequency, grid_frequency_100ms]` | loaders that drop unsampled raw lines before parsing; the reader recounts their `packet_order` over the sampled rows |

## Parquet copies (#158)

Parsing the raw files row by row is slow: a first read of a big source takes minutes to hours. The `guardian_layer.ai.datasets.parquet` package exports each source once to Parquet, in the columns `LabelledWindows.collect` builds, and reads it back with polars into the same `RawReadings`.

| Module | What it does |
|---|---|
| `export` | `ParquetExporter(settings).export(names, out)` runs the loaders with sampling off and writes `out/<source>/part-*.parquet` (zstd). A source's folder only appears once its export has finished. |
| `cut` | `cut_copy(full, out, settings)` writes the shared copy: each source in `injection.sample_every_hours` keeps only the blocks of its short-model pair, plus its long-model pair when `long_injection.sample_every_hours` names it. Every other source is copied whole. |
| `reader` | `ParquetReadings(settings).raw(source)` filters to the sampled blocks with pushed-down `skipped_types` filtering, stops at `max_readings`, and recounts `packet_order` for the `presampled` sources; `block_bounds`, `scan_block`, and `collect_block` scan range-pruned `[t_start, t_end)` blocks for streaming. The result equals `collect` on a raw read. |
| `manifest` | `manifest.json` (rows, sensors, time span, size, loader settings, cut pairs) and the `README.md` beside it. |

Research reads only Parquet: `datasets.root` (default `../datasets`) is the copy's folder, and `research/shared/data.py` reads it through `ParquetReadings` on every call, with no readings cache (a read takes seconds). The research feature-table caches key on `data_key`: each source's manifest entry and its loader settings, so a new export or a changed loader setting builds the tables again. The raw files are needed only to export, so they can live elsewhere, such as an external drive.

The copy holds every reading of every source, so it reads with any sampling settings: changing `sample_every_hours` or `block_hours` costs seconds instead of a raw read. The full copy of all 21 sources is 13.3 GB, so it can be shared as it is. If it ever grows too big to share, `cut` writes a smaller copy with `array_of_things`, `grid_frequency` and `grid_frequency_100ms` cut to the recorded pairs.

Build and cut it with (a relative `--raw`, `--full` or `--out` is under the project root, as `datasets.root`):

```powershell
uv run python -m guardian_layer.ai.datasets.parquet export --raw <raw datasets folder> --out ../datasets
uv run python -m guardian_layer.ai.datasets.parquet cut --full ../datasets --out ../datasets_shared
```

`export --sources jena nab` exports only those sources and keeps the others in the manifest.

A read fails loudly instead of building a different dataset:

- `ParquetSettingsMismatch` when a source's loader settings changed since the export, or when a cut source is read with a sampling pair it was not cut to (for example `every_hours: 1` on the shared copy);
- `ParquetSourceMissing` when the copy has no such source;
- `ParquetManifestMissing` when the folder is not a Parquet copy.

Measured on 2026-11-26 (raw read with `collect` vs Parquet read, identical arrays):

| Source | Readings | Parquet size | Raw read | Parquet read |
|---|---|---|---|---|
| `jena` | 842,088 | 2.6 MB | 16.5 s | 0.08 s |
| `intel_lab` | 6,630,162 | 28.8 MB | 126.1 s | 0.39 s |
| `uci_household` | 12,295,680 | 31.5 MB | 165.2 s | 0.73 s |

Measured on 2026-11-27 on the full copy, with the sampling in `config/datasets.yaml` (identical arrays):

| Source, model | Readings | Raw read | Parquet read |
|---|---|---|---|
| `grid_frequency`, short | 3,589,248 | 98 s | 1.5 s |
| `grid_frequency_100ms`, short | 7,718,483 | 190 s | 1.5 s |
| `array_of_things`, short | 8,542,093 | 1,896 s | 10.2 s |
| `array_of_things`, long | 44,279,527 | 2,839 s | 21.1 s |

The full export took about 22 hours, nearly all of it for Array of Things (3.19 billion readings, 11.4 GB).

### Block streaming (#186)

`BlockStreamBuilder` (`ai/datasets/streaming.py`) builds large sampled Parquet sources one `[t_start, t_end)` block at a time instead of materializing every sampled block in memory at once:

- **Pass 1 (`plan(source)`)** scans projected columns block-by-block through `ParquetReadings.collect_block` (with `skipped_types` pushed down into `scan_block`) to find fast sensors, the global start timestamp, natural sensor ranking, presampled `packet_order` offsets, exact global train/validation cuts across all blocks (raising `NoEligibleWindows` if none exist), and within-window training statistics + QARTOD `CleanScreen` flags.
- **Pass 2 (`prepare_block` / `build_block`)** reads one non-empty block at a time, injects faults with per-block seed `(seed, block_id)`, computes features preserving global `window` numbers, and joins per-block `WindowDataset`s via `concat_datasets`.

In `research/shared/long_window.py`, `long_table()` and `build_parts()` check `should_stream()` before calling `long_source()` and dispatch to `stream_long_source()` whenever `entry.rows > parquet.stream_above_rows` and the sampling pair has non-overlapping blocks with inter-block gap at least `window_seconds`. Each block is prepared and screened once via `prepare_block()` across all specs and configurations, while `clean_block_columns_path` and `ReuseRunner` are scoped per `(long_window, wide)` group (sharing per-block clean columns cached under `long_clean_columns/*_b*.pkl` across seeds in that group) and the loky worker pool is reset between blocks.

## How to add a dataset loader

This adds a new source `my_source` that `DatasetFactory` can build by name.

1. In `src/guardian_layer/utils/dataset_config.py`, add a settings class for its files and columns, and a field for it on `DatasetSettings`:

   ```python
   class MySourceSettings(BaseModel):
       model_config = ConfigDict(extra="forbid")
       folder: str = "my_source"
       data_file: str = "data.csv"
       unit: str = "m"


   # inside DatasetSettings
   my_source: MySourceSettings = MySourceSettings()
   ```

2. Add the same values under `my_source:` in `config/datasets.yaml`. The defaults in the module and the YAML stay equal.
3. Add its measured period to `injection.sample_seconds` (YAML and `InjectionSettings`). `LabelledWindows.read` refuses a source without one.
4. Create `src/guardian_layer/ai/datasets/my_source.py`. Parse rows into `DatasetRow`s and hand them to `to_readings`:

   ```python
   import csv
   from collections.abc import Iterator

   from guardian_layer.ai.dataset_factory import DatasetFactory
   from guardian_layer.ai.datasets.common import (
       dataset_path,
       open_text,
       parse_float,
       to_readings,
       to_utc,
   )
   from guardian_layer.ai.interface.dataset_interface import DatasetInterface
   from guardian_layer.utils.schema import DatasetRow, LabeledReading


   @DatasetFactory.register("my_source")
   class MySource(DatasetInterface):
       def rows(self) -> Iterator[DatasetRow]:
           config = self.settings.my_source
           path = dataset_path(self.settings, config.folder, config.data_file)
           with open_text(path) as stream:
               for row in csv.DictReader(stream):
                   value = parse_float(row["value"])
                   if value is not None:
                       yield DatasetRow(
                           to_utc(row["time"]), row["station"], "level", config.unit, value
                       )

       def load(self) -> Iterator[LabeledReading]:
           return to_readings("my_source", self.rows())
   ```

   Pass `sort=True` if the file isn't in time order. Stream big files instead of sorting them.
5. Import the class in `src/guardian_layer/ai/datasets/__init__.py` and add it to `__all__`. That import is what registers it.
6. Add `tests/ai/datasets/test_my_source.py`. As `test_intel_lab.py` does, write a few rows into `tmp_path` and build the loader with `DatasetSettings(root=str(tmp_path))`.

To check it, run:

```bash
uv run pytest tests/ai/datasets/test_my_source.py -q
```

```bash
uv run python -c "from guardian_layer.ai.dataset_factory import DatasetFactory; print('my_source' in DatasetFactory.names())"
```

If you get `ValueError: dataset already registered`, another loader already uses that name. If you get `FileNotFoundError: dataset file not found`, check `root` and the file names in your YAML block.

## Related

- [pipelines.md](pipelines.md): the features `LabelledWindows` computes through `PreProcess` and `Decompose`
- [inference.md](inference.md): the model trained on `WindowDataset`
- [README.md](README.md): how this offline path fits with the live one
