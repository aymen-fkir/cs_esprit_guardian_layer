# Preprocessing Pipeline (#9) — Design

Issue: #9 · Branch: `feat/9-preprocessing-pipeline` · Squad: Data & AI

## Goal

Turn one 20-second window of raw telemetry (agreed schema) into a fixed set of numeric
features per sensor, ready for one anomaly model shared by all sensor types. Covers the
#9 scope set by the lead: data deduplication, signal decoupling, feature engineering, and
an exploration of how to train the general-purpose model.

## Constraints (from the lead)

- Follow the meeting schema; don't import unmerged code (Dev's `Sensor` in #38, storage in
  #42). Messages are plain dicts.
- All `metadata` is optional, including `type`; some messages have no `metadata` at all.
- Write our own class now; it will be adapted to Dev's interface later.
- Decoupling: compare several methods and give arguments for the chosen one.
- Don't edit `pyproject.toml` config; dependencies only via `uv add`.
- Tests in `tests/preprocessing/`; snake_case; comment the code.

## Input and output

Input: `window: list[dict]`, the messages of one 20 s window in **arrival order**, from any
number of sensors. Message shape (agreed schema):

```json
{"sensor_id": "water_level-03", "cluster_id": "water_level", "value": 42.7, "unit": "cm",
 "timestamp": "2026-10-02T00:00:07Z",
 "metadata": {"lat": 36.79, "lon": 10.18, "packet_order": 8, "type": "water_level",
              "upper_range": 300.0, "lower_range": 0.0}}
```

Output: `dict[str, dict[str, float]]` — `{sensor_id: {feature_name: value}}` for every sensor
in the window. Every sensor gets the **same feature keys** (fixed-length vector for one
model); a value that can't be computed is `0.0`. The inner dict matches the shape of
#42's `TransformedWindow.features` without importing it.

## Structure

```
src/guardian_layer/preprocessing/
├── __init__.py         exports Preprocessor
├── deduplication.py    deduplicate(): unique messages + per-sensor packet counters
├── decoupling.py       decomposition methods: values -> dict[str, float]
├── features.py         normalization, resampling, per-sensor window features
├── spatial.py          k=5 nearest same-cluster neighbour deltas
└── preprocessor.py     Preprocessor.process(window): chains the above

tests/preprocessing/    one test file per module
research/
├── decoupling/         compare.py + results.md
└── general_model/      explore.py + results.md
```

Dependencies: `numpy` (runtime). Research only, as dev dependencies: `scikit-learn`,
`xgboost`. All added with `uv add` / `uv add --dev`.

## Data flow

```
window
  -> deduplicate            unique messages + packet counters per sensor
  -> group by sensor_id, sort by timestamp
  -> normalize              range scaling with fallback, else z-score
  -> features               value features + packet counters + decoupling features
  -> spatial                deltas vs nearest same-cluster neighbours
  -> {sensor_id: {feature: float}}
```

## Deduplication

Stateless, within one window (windows overlap, so remembering across windows would drop
legitimate repeats).

- Key: `(sensor_id, packet_order)` when `metadata.packet_order` exists; otherwise
  `(sensor_id, timestamp, value)`.
- Keep the first arrival of each key, drop the rest.
- Packet counters per sensor (from arrival order, messages with `packet_order` only):
  - `duplicate_count`: dropped copies.
  - `out_of_order_count`: `packet_order` lower than the highest seen before it by 1–2.
  - `replay_count`: `packet_order` lower than the highest seen before it by more than 2.
  - `packet_gap_max`: largest number of missing `packet_order` values between consecutive
    received ones (sorted, unique).
- Sensors without `packet_order` get all counters `0.0`.

## Normalization and resampling

Per sensor, after sorting by `timestamp`:

- Scale: `(value - lower_range) / (upper_range - lower_range)`, 0–1 inside the range.
- Range fallback: the sensor's own range → the range of another message in the same
  cluster in this window → z-score within the window (`(v - mean) / std`, all `0.0` when
  `std == 0`). Feature `has_range` = 1.0 when a range was used, else 0.0. The lead's
  "database history" step waits for #42.
- Cluster key: `cluster_id`, else `metadata.type`, else the sensor's own id.
- Resample the normalized values onto a 1-second grid (linear interpolation) for the
  decoupling methods; raw-time features use the real timestamps.

## Features

| Key | Definition |
|---|---|
| `sample_count` | readings after dedup |
| `has_range` | 1.0 if range scaling was used |
| `mean`, `variance` | of normalized values |
| `rolling_variance_max` | max variance over 5-sample sub-windows |
| `rate_of_change_mean_abs`, `rate_of_change_max_abs` | abs(Δvalue / Δseconds) between consecutive readings |
| `flatline_ratio` | share of consecutive readings with zero change (stuck) |
| `duplicate_count`, `out_of_order_count`, `replay_count`, `packet_gap_max` | from dedup |
| decoupling keys | from the selected method (below) |
| `spatial_delta_mean`, `spatial_delta_last`, `neighbor_count` | from spatial |

## Decoupling methods

One signature: `decompose(values: np.ndarray) -> dict[str, float]` on the resampled,
normalized values, fixed keys per method, all `0.0` when fewer than 4 readings.

- `none`: no keys. Baseline proving whether decoupling helps.
- `fft`: mean removed, real FFT, DC excluded; `fft_low`, `fft_mid`, `fft_high` = share of
  energy in each third of the spectrum (sum to 1, all 0 for a constant signal);
  `fft_peak` = dominant frequency as a fraction of Nyquist.
- `haar`: Haar wavelet on the last 2^k samples, up to 3 levels; `haar_d1_energy`,
  `haar_d2_energy`, `haar_d3_energy` = mean squared detail coefficients per level;
  `haar_d1_max_abs` = largest level-1 detail (a spike).

`Preprocessor(method=...)` selects one; the default is `"haar"` until the research picks
the winner.

## Spatial deltas

Per sensor, using normalized values:

- Neighbours: other sensors in the same cluster. If the sensor and at least one neighbour
  have `lat`/`lon`, take the 5 nearest by haversine distance among those with
  coordinates; otherwise use all other sensors in the cluster.
- `spatial_delta_mean` = sensor's window mean − neighbours' mean of window means.
- `spatial_delta_last` = sensor's last value − neighbours' mean of last values.
- `neighbor_count` = neighbours used; all three `0.0` when there are none.
- Report's "time-weighted" k-NN: left out until research shows it matters.

## Research

Both scripts use labelled data from `mocks.telemetry_generator.generate` (on main),
cut into 20 s windows sliding by 10 s. A sensor-window is labelled with every anomaly
type among its lines.

- `research/decoupling/compare.py`: build features with `none`, `fft`, `haar`; train an
  Isolation Forest on training seeds; evaluate on unseen seeds. Report precision, recall,
  F1 and PR-AUC overall and recall per anomaly type, plus feature time per window.
  `results.md`: table + argument for the chosen method.
- `research/general_model/explore.py`: one model for all sensor types on the chosen
  features — Isolation Forest (unsupervised) vs XGBoost (supervised, from the report),
  trained on all types together, tested on unseen seeds. `results.md` also gives a
  reasoned short-list of next steps not run here: time-series foundation models
  (Chronos, TimesFM) and self-supervised pretraining.
- Both write-ups state the caveat: the generator's normal signal is a pure sine wave, so
  results must be rechecked on real data.

## Testing

`tests/preprocessing/`, small hand-written windows:

- dedup: duplicate dropped, counters correct, no-metadata fallback key.
- normalization: own range, same-cluster fallback, z-score fallback, constant values.
- features: stuck window → `flatline_ratio` 1.0; jump → high `rate_of_change_max_abs`;
  every sensor has the same key set.
- decoupling: constant signal → zero high-frequency / detail energy; fewer than 4
  readings → zeros; keys fixed per method.
- spatial: nearest-5 selection, whole-cluster fallback without coordinates, no
  neighbours → zeros.
- Preprocessor: end-to-end on a small generated window, one entry per sensor.

Research scripts are not unit-tested; their output is the evidence.

## Out of scope

Payload validation (removed from #9 by the lead), DB range history (#42), Dev interface
adapter (#38), time-weighted k-NN, running foundation models.
