# Short-window model: anomalies inside one 20 s window (#96, part 1)

## 1. Question

#13 split anomaly detection into a short-window model (20-60 s, the live stream) and a
long-window model (hours to days, from the database). This is the short one: a model
for the anomalies that show up within one 20 s window, trained on the only data fast
enough for such a window, and compared with the current model (section 4 of
`research/research.ipynb`, Intel Lab only) and with the other model families of
section 3.

**Short answer.**

- **The target is met as set:** no false alarm on clean generator windows (0.000 in
  test 2 and test 3, budget 4 %), and a held-out grid PR-AUC far above the current
  model's (0.873 vs 0.076 at 1 s, 0.961 vs 0.077 at 100 ms). The current model flags
  every grid window (false alarms 1.000) and 88 % of clean generator windows.
- **But the saved threshold is too strict for the kinds this model exists for.** It is
  about 0.995. On the grid test windows it keeps false alarms near 0 but misses most fast
  malfunctions: at 1 s it catches 18 % of spikes, 3 % of noise and 5 % of oscillations
  (at 100 ms: 4 %, 3 %, 36 %). At 0.5 the same model catches 87-99 % of them, for 12.5 %
  false alarms at 1 s and 5.0 % at 100 ms. The ranking is good (PR-AUC); the threshold is
  the weak point. Two likely causes, not measured apart here: it is picked on the pooled
  validation windows, where generator windows are the largest share and are easy; and
  it is picked on the scores of the model fitted without the validation windows, then
  kept for the model refitted with them, whose scores near 0.995 can sit elsewhere.
- **Live timing matters a lot.** With the 100 ms timestamps cut to whole seconds, as the
  Twin sends them, PR-AUC falls from 0.961 to 0.541, and spikes, noise and oscillations
  are almost never caught (`stuck` still is: 0.945). `PreProcess` orders a sensor's readings by (timestamp, value), so ten
  readings sharing a second lose their order.
- **It does not generalize to a source it never saw.** Trained without the source,
  PR-AUC is 0.176 on grid 1 s (0.873 with it), 0.332 on grid 100 ms (0.961) and 0.106
  on the generator (0.999). The live Twin is such a source.
- **XGBoost stays the best family.** Anomaly-or-not PR-AUC on grid 1 s: XGBoost 0.870,
  logistic regression 0.433, Isolation Forest 0.349, LOF 0.208; on 100 ms 0.950, 0.665,
  0.363, 0.293. Isolation Forest does well only on the generator (0.843). #9's verdict on
  Intel Lab holds for short windows too.
- **Latency:** 119 ms (p50) and 133 ms (p99) for one window of 42 sensors x 200
  readings, well inside the 10 s between windows.
- **Recommendation:** not ready for the live pipeline yet. First a threshold per source
  (or per normalization path) picked on grid validation windows, and the whole-second
  ordering fix in `PreProcess`; then re-run this section.

## 2. Setup

- **Data** (grid frequency only among the real sources is fast enough for 20 s; no
  industrial data, no Twin data):
  - `grid_frequency`: 25 stations at 1 s, 3,589,248 readings (2 h kept in every 53 h);
    20 readings per window.
  - `grid_frequency_100ms`: 4 stations at 0.1 s, 7,718,483 readings (2 h in every 31 h);
    200 readings per window.
  - The generator (`mocks/telemetry_generator.py`): clean runs (`anomaly_rate=0`) of
    3,600 s, 20 sensors, read through `LabelledWindows` like a loader. The sensor
    without metadata is left out (`read` needs its `packet_order` and type). Runs
    100-149 train; runs 0-2 (section 5's seeds) are only tested.
- **Windows:** 20 s of time (`injection.window_seconds = 20`), non-overlapping, with
  the readings at their real spacing (before this change every slot was one second
  apart, which made the rate-of-change features of the 100 ms data 10x too small).
- **Kinds,** injected into 10 % of the eligible sensor-windows and sized by each type's
  within-window spread, as in #95: `stuck`, `spike`, `noise`, `oscillation`
  (`sensor_malfunction`), `sine`, `ramp`, `pattern`, `uniform` (`not_sensor_data`), and
  `spoof` (no model label: scored with the static check only). `drift` is left to the
  long-window model: inside 20 s it looks like normal change.
- **Split** (injection seed 0; seeds 1-2 within 0.1 %, and within 1 % for the gap):

  | source | training | validation | test | dropped by the gap |
  |---|---|---|---|---|
  | grid_frequency | 99,808 | 24,952 | 53,512 | 275 |
  | grid_frequency_100ms | 20,622 | 5,160 | 11,477 | 1,012 |
  | generator (runs 100-149) | 135,760 | 33,940 | runs 0-2 | 0 |

  - Each grid source is cut once in time: its first 70 % trains, the last 30 % tests.
    The training windows in the 2 h before the cut (one sampled block) are dropped, so
    no continuous stretch of signal lies on both sides; the same gap separates the
    validation windows from the rest of training.
  - Generator training runs train on all their windows; the tested runs (0-2) never
    train.
  - No anomaly is cut in two: every fault lies inside one window, and a window is
    either training or test. Every kind is present on both sides of every source
    (checked by an assert).
- **Model:** section 4's (`BaselineModel.fit`: XGBoost, 100 trees, depth 6, balanced
  class weights, `feature_keys("none")`, classes `sensor_malfunction` and
  `not_sensor_data`). The threshold is not 0.5: it is the best-F1 threshold on the last
  20 % of each source's training windows (section 7 found 0.5 far too low for this
  model), then the model is refitted on all training windows. Picked thresholds:
  0.9952, 0.9963, 0.9966 (on the validation windows, with the model fitted without
  them: F1 0.85, false alarms 1.4-1.9 %; all sources pooled). The seed-0 model
  is saved in `models/short_window/` (git-ignored) with `metrics.json`, and loads with
  `AnomalyDetector.from_directory`. The table rows "short-window @ 0.5" are the same
  model at 0.5.
- **Tests,** every cell mean ± sample sd over injection seeds 0-2:
  1. each grid source's held-out windows; for 100 ms also with the timestamps cut to
     whole seconds (`whole_second_window`);
  2. section 5 (`evaluate_seed`, unchanged) on generator runs 0-2 with the generator's
     own labels (value faults `out_of_range`, `spoofed`, `stuck`; packet problems kept
     apart), run with the seed-0 model;
  3. generator runs 0-2 through `LabelledWindows` with the injected kinds, every window.
- **Unseen source:** each source left out of training in turn (same recipe: gap,
  validation, threshold), scored on the same rows as the main model.
- **Model families:** section 3's `EXPLORE_MODELS` unchanged (Isolation Forest and LOF,
  5 seeds each; binary XGBoost; logistic regression), anomaly or not, fitted on the same
  training rows. PR-AUC is the comparison that does not depend on a threshold; the
  other columns are at each model's own cut (the training fault share for Isolation
  Forest and LOF, 0.5 for the others).
- **Compared model:** the Intel-only model of section 4 (`models/anomaly_baseline`).
  The all-sources model of #95 was not kept, so it is not compared.
- **Target** (set with the design): at most 4 % false alarms on clean generator
  windows, and a higher held-out grid PR-AUC than the current model. The design first
  tied the 4 % to the rules of section 5; their 3.7 % is almost all the notebook-only
  stuck rule (`STUCK_RUN = 3`) firing on normal water-level readings (3 equal values in
  a row in 14.1 % of clean `water_level` windows: 0.01 m rounding on 0.03 m noise), so
  the rule rows of test 2 are not a baseline and the 4 % is a plain budget.
- **Metrics:** `false_alarms` is the share of the normal windows flagged;
  `recall_<kind>` the share of that kind's windows flagged; per-class precision, recall
  and F1 count a flagged window as the class the model names.
- **Reproduce:** run section 8 of `research/research.ipynb` (`short_main()`; needs the
  section 4 model). Everything is seeded. This output took 1,556 s (26 minutes) on a
  16-CPU Windows machine (Python 3.12.12, XGBoost 3.4.1), after the first read of the
  two grid sources (about 10 minutes, then cached).

## 3. Results

Output of `short_main()`, pasted verbatim, except the model path on the first line,
shortened to the repository-relative one (the run printed the local absolute path).

```
model: models/short_window; settings: {"window_seconds": 20, "injection_seeds": [0, 1, 2], "generator_training_runs": [100, 149], "generator_evaluation_runs": [0, 1, 2], "generator_run_seconds": 3600, "gap_windows": {"grid_frequency": 360, "grid_frequency_100ms": 360}, "kinds": ["stuck", "spike", "noise", "oscillation", "spoof", "sine", "ramp", "pattern", "uniform"], "seconds": 1556}
latency, 42 sensors x 200 readings: {"sensors": 42.0, "readings": 8400.0, "p50_ms": 118.52589999034535, "p99_ms": 133.18909299356164}
target (false alarms <= 0.04, PR-AUC above): met=True
{
  "test 2 clean false alarms": 0.0,
  "test 3 false alarms": 0.0,
  "grid_frequency PR-AUC, short minus Intel-only": 0.7967446892436513,
  "grid_frequency_100ms PR-AUC, short minus Intel-only": 0.8833743991931384
}

## Test 1, grid_frequency

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 0.962 ± 0.010 | 0.480 ± 0.030 | 0.640 ± 0.025 | 0.002 ± 0.001 | 0.873 ± 0.005 | 0.911 ± 0.023 | 0.182 ± 0.044 | 0.033 ± 0.013 | 0.048 ± 0.013 | 0.735 ± 0.074 | 0.994 ± 0.003 | 0.806 ± 0.034 | 0.180 ± 0.051 | 0.989 ± 0.005 | 0.269 ± 0.011 | 0.423 ± 0.014 | 0.924 ± 0.017 | 0.673 ± 0.042 | 0.778 ± 0.023 |
| short-window @ 0.5 | 0.433 ± 0.008 | 0.969 ± 0.000 | 0.599 ± 0.008 | 0.125 ± 0.005 | 0.873 ± 0.005 | 1.000 ± 0.000 | 0.958 ± 0.001 | 0.890 ± 0.004 | 0.911 ± 0.007 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.999 ± 0.002 | 0.998 ± 0.002 | 0.279 ± 0.010 | 0.839 ± 0.005 | 0.419 ± 0.011 | 0.656 ± 0.017 | 0.954 ± 0.005 | 0.777 ± 0.012 |
| Intel-only (section 4) | 0.080 ± 0.000 | 0.884 ± 0.005 | 0.148 ± 0.001 | 1.000 ± 0.000 | 0.076 ± 0.001 | 0.055 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.035 ± 0.001 | 0.592 ± 0.022 | 0.065 ± 0.001 | 0.046 ± 0.001 | 0.221 ± 0.001 | 0.076 ± 0.001 |

## Test 1, grid_frequency_100ms

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 0.998 ± 0.002 | 0.630 ± 0.019 | 0.772 ± 0.013 | 0.000 ± 0.000 | 0.961 ± 0.002 | 0.911 ± 0.042 | 0.038 ± 0.045 | 0.030 ± 0.024 | 0.357 ± 0.087 | 0.976 ± 0.016 | 1.000 ± 0.000 | 0.944 ± 0.049 | 0.889 ± 0.101 | 0.988 ± 0.006 | 0.295 ± 0.016 | 0.454 ± 0.019 | 0.975 ± 0.008 | 0.949 ± 0.028 | 0.961 ± 0.010 |
| short-window @ 0.5 | 0.663 ± 0.021 | 0.972 ± 0.007 | 0.788 ± 0.013 | 0.050 ± 0.003 | 0.961 ± 0.002 | 0.989 ± 0.005 | 0.952 ± 0.028 | 0.865 ± 0.027 | 0.989 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.004 | 1.000 ± 0.000 | 0.485 ± 0.024 | 0.910 ± 0.010 | 0.633 ± 0.018 | 0.946 ± 0.003 | 0.990 ± 0.005 | 0.968 ± 0.003 |
| Intel-only (section 4) | 0.083 ± 0.004 | 0.885 ± 0.006 | 0.151 ± 0.006 | 1.000 ± 0.000 | 0.077 ± 0.005 | 0.039 ± 0.015 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.016 ± 0.009 | 0.022 ± 0.012 | 0.018 ± 0.010 | 0.036 ± 0.002 | 0.733 ± 0.011 | 0.069 ± 0.003 |
| short-window, whole-second timestamps | 0.818 ± 0.128 | 0.294 ± 0.060 | 0.425 ± 0.041 | 0.008 ± 0.009 | 0.541 ± 0.025 | 0.945 ± 0.022 | 0.002 ± 0.004 | 0.000 ± 0.000 | 0.147 ± 0.166 | 0.199 ± 0.258 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.100 ± 0.145 | 0.464 ± 0.025 | 0.224 ± 0.011 | 0.302 ± 0.015 | 0.191 ± 0.140 | 0.073 ± 0.098 | 0.097 ± 0.120 |

## Test 3, generator

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 1.000 ± 0.000 | 0.957 ± 0.007 | 0.978 ± 0.004 | 0.000 ± 0.000 | 0.999 ± 0.000 | 0.740 ± 0.052 | 1.000 ± 0.000 | 0.965 ± 0.015 | 0.987 ± 0.003 | 0.993 ± 0.006 | 1.000 ± 0.000 | 0.945 ± 0.040 | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.921 ± 0.014 | 0.959 ± 0.007 | 0.995 ± 0.002 | 0.986 ± 0.006 | 0.991 ± 0.002 |
| short-window @ 0.5 | 0.963 ± 0.004 | 0.994 ± 0.003 | 0.978 ± 0.004 | 0.004 ± 0.000 | 0.999 ± 0.000 | 0.957 ± 0.021 | 1.000 ± 0.000 | 0.993 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.927 ± 0.003 | 0.982 ± 0.008 | 0.953 ± 0.005 | 0.992 ± 0.004 | 0.999 ± 0.001 | 0.996 ± 0.002 |
| Intel-only (section 4) | 0.086 ± 0.004 | 0.810 ± 0.025 | 0.155 ± 0.006 | 0.871 ± 0.001 | 0.214 ± 0.036 | 0.752 ± 0.049 | 0.843 ± 0.010 | 0.959 ± 0.004 | 0.974 ± 0.013 | 0.957 ± 0.021 | 0.125 ± 0.040 | 0.959 ± 0.008 | 1.000 ± 0.000 | 0.047 ± 0.003 | 0.883 ± 0.015 | 0.089 ± 0.006 | 0.640 ± 0.061 | 0.296 ± 0.055 | 0.405 ± 0.063 |

## Test 3, spoofed_data rule

| | recall_spoof | normal_flagged | not_checked |
|---|---|---|---|
| StaticCheck.spoofed_data | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Unseen source

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grid_frequency: seen | 0.962 ± 0.010 | 0.480 ± 0.030 | 0.640 ± 0.025 | 0.002 ± 0.001 | 0.873 ± 0.005 | 0.911 ± 0.023 | 0.182 ± 0.044 | 0.033 ± 0.013 | 0.048 ± 0.013 | 0.735 ± 0.074 | 0.994 ± 0.003 | 0.806 ± 0.034 | 0.180 ± 0.051 | 0.989 ± 0.005 | 0.269 ± 0.011 | 0.423 ± 0.014 | 0.924 ± 0.017 | 0.673 ± 0.042 | 0.778 ± 0.023 |
| grid_frequency: unseen | 0.047 ± 0.012 | 0.263 ± 0.076 | 0.080 ± 0.020 | 0.523 ± 0.019 | 0.176 ± 0.015 | 0.982 ± 0.030 | 0.086 ± 0.148 | 0.040 ± 0.052 | 0.083 ± 0.082 | 0.033 ± 0.050 | 0.835 ± 0.059 | 0.005 ± 0.005 | 0.091 ± 0.157 | 0.436 ± 0.373 | 0.280 ± 0.085 | 0.253 ± 0.139 | 0.028 ± 0.016 | 0.201 ± 0.017 | 0.048 ± 0.025 |
| grid_frequency_100ms: seen | 0.998 ± 0.002 | 0.630 ± 0.019 | 0.772 ± 0.013 | 0.000 ± 0.000 | 0.961 ± 0.002 | 0.911 ± 0.042 | 0.038 ± 0.045 | 0.030 ± 0.024 | 0.357 ± 0.087 | 0.976 ± 0.016 | 1.000 ± 0.000 | 0.944 ± 0.049 | 0.889 ± 0.101 | 0.988 ± 0.006 | 0.295 ± 0.016 | 0.454 ± 0.019 | 0.975 ± 0.008 | 0.949 ± 0.028 | 0.961 ± 0.010 |
| grid_frequency_100ms: unseen | 0.399 ± 0.176 | 0.314 ± 0.178 | 0.298 ± 0.100 | 0.082 ± 0.105 | 0.332 ± 0.074 | 0.839 ± 0.086 | 0.135 ± 0.203 | 0.188 ± 0.178 | 0.370 ± 0.286 | 0.380 ± 0.289 | 0.000 ± 0.000 | 0.310 ± 0.294 | 0.333 ± 0.192 | 0.485 ± 0.390 | 0.314 ± 0.195 | 0.266 ± 0.066 | 0.328 ± 0.064 | 0.138 ± 0.151 | 0.163 ± 0.131 |
| generator: seen | 1.000 ± 0.000 | 0.957 ± 0.007 | 0.978 ± 0.004 | 0.000 ± 0.000 | 0.999 ± 0.000 | 0.740 ± 0.052 | 1.000 ± 0.000 | 0.965 ± 0.015 | 0.987 ± 0.003 | 0.993 ± 0.006 | 1.000 ± 0.000 | 0.945 ± 0.040 | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.921 ± 0.014 | 0.959 ± 0.007 | 0.995 ± 0.002 | 0.986 ± 0.006 | 0.991 ± 0.002 |
| generator: unseen | 0.068 ± 0.016 | 0.126 ± 0.016 | 0.086 ± 0.011 | 0.186 ± 0.075 | 0.106 ± 0.019 | 0.956 ± 0.039 | 0.108 ± 0.035 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.068 ± 0.016 | 0.257 ± 0.012 | 0.106 ± 0.020 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Model families: Test 1, grid_frequency

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | 0.448 ± 0.062 | 0.272 ± 0.037 | 0.334 ± 0.017 | 0.035 ± 0.013 | 0.349 ± 0.016 | 0.694 ± 0.083 | 0.470 ± 0.052 | 0.303 ± 0.045 | 0.059 ± 0.032 | 0.053 ± 0.033 | 0.089 ± 0.049 | 0.228 ± 0.077 | 0.300 ± 0.063 |
| lof | 0.252 ± 0.008 | 0.300 ± 0.026 | 0.274 ± 0.014 | 0.088 ± 0.006 | 0.208 ± 0.008 | 0.375 ± 0.052 | 0.491 ± 0.054 | 0.283 ± 0.048 | 0.106 ± 0.016 | 0.107 ± 0.023 | 0.246 ± 0.070 | 0.514 ± 0.023 | 0.299 ± 0.039 |
| xgboost | 0.507 ± 0.006 | 0.956 ± 0.000 | 0.662 ± 0.005 | 0.092 ± 0.003 | 0.870 ± 0.005 | 0.999 ± 0.001 | 0.944 ± 0.010 | 0.837 ± 0.007 | 0.883 ± 0.005 | 0.996 ± 0.005 | 1.000 ± 0.000 | 0.998 ± 0.003 | 0.992 ± 0.003 |
| logistic_regression | 0.338 ± 0.010 | 0.804 ± 0.006 | 0.476 ± 0.010 | 0.156 ± 0.008 | 0.433 ± 0.004 | 0.796 ± 0.008 | 0.917 ± 0.017 | 0.816 ± 0.020 | 0.883 ± 0.012 | 0.997 ± 0.003 | 0.000 ± 0.000 | 0.996 ± 0.004 | 0.991 ± 0.004 |

## Model families: Test 1, grid_frequency_100ms

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | 0.094 ± 0.003 | 0.996 ± 0.009 | 0.173 ± 0.005 | 0.972 ± 0.006 | 0.363 ± 0.024 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.969 ± 0.069 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| lof | 0.106 ± 0.007 | 0.731 ± 0.051 | 0.185 ± 0.011 | 0.628 ± 0.040 | 0.293 ± 0.037 | 0.990 ± 0.009 | 0.872 ± 0.101 | 0.210 ± 0.083 | 0.865 ± 0.117 | 0.814 ± 0.175 | 1.000 ± 0.000 | 0.888 ± 0.089 | 0.256 ± 0.122 |
| xgboost | 0.698 ± 0.022 | 0.953 ± 0.010 | 0.806 ± 0.011 | 0.042 ± 0.003 | 0.950 ± 0.004 | 0.989 ± 0.005 | 0.891 ± 0.033 | 0.807 ± 0.037 | 0.967 ± 0.037 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.004 | 1.000 ± 0.000 |
| logistic_regression | 0.356 ± 0.029 | 0.787 ± 0.004 | 0.489 ± 0.028 | 0.146 ± 0.012 | 0.665 ± 0.015 | 0.672 ± 0.020 | 0.641 ± 0.040 | 0.992 ± 0.015 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

## Model families: Test 3, generator

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | 0.992 ± 0.009 | 0.368 ± 0.063 | 0.533 ± 0.065 | 0.000 ± 0.000 | 0.843 ± 0.033 | 0.553 ± 0.093 | 0.544 ± 0.173 | 0.371 ± 0.173 | 0.210 ± 0.148 | 0.190 ± 0.110 | 0.001 ± 0.002 | 0.045 ± 0.041 | 1.000 ± 0.000 |
| lof | 0.435 ± 0.033 | 0.338 ± 0.026 | 0.379 ± 0.021 | 0.045 ± 0.007 | 0.317 ± 0.012 | 0.280 ± 0.048 | 0.207 ± 0.039 | 0.293 ± 0.074 | 0.305 ± 0.046 | 0.377 ± 0.049 | 0.369 ± 0.025 | 0.303 ± 0.054 | 0.555 ± 0.113 |
| xgboost | 0.981 ± 0.001 | 0.991 ± 0.002 | 0.986 ± 0.001 | 0.002 ± 0.000 | 0.999 ± 0.000 | 0.933 ± 0.003 | 1.000 ± 0.000 | 0.991 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| logistic_regression | 0.121 ± 0.029 | 0.312 ± 0.022 | 0.173 ± 0.027 | 0.239 ± 0.066 | 0.224 ± 0.013 | 0.981 ± 0.016 | 0.202 ± 0.066 | 0.093 ± 0.090 | 0.093 ± 0.087 | 0.067 ± 0.059 | 0.028 ± 0.038 | 0.077 ± 0.067 | 0.948 ± 0.089 |

## Test 2, Model vs rules, all sensor types

| | precision | recall | f1 | false_alarms | recall_out_of_range | recall_spoofed | recall_stuck |
|---|---|---|---|---|---|---|---|
| short-window / model | 0.999 ± 0.002 | 0.732 ± 0.039 | 0.845 ± 0.026 | 0.000 ± 0.000 | 0.819 ± 0.017 | 0.984 ± 0.014 | 0.522 ± 0.040 |
| short-window / rules | 0.658 ± 0.043 | 0.693 ± 0.034 | 0.675 ± 0.037 | 0.038 ± 0.003 | 1.000 ± 0.000 | 0.091 ± 0.030 | 0.907 ± 0.015 |
| short-window / rules + model | 0.728 ± 0.030 | 0.962 ± 0.006 | 0.829 ± 0.017 | 0.038 ± 0.003 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.915 ± 0.018 |
| Intel-only (section 4) / model | 0.071 ± 0.004 | 0.640 ± 0.026 | 0.127 ± 0.007 | 0.882 ± 0.003 | 0.780 ± 0.062 | 0.742 ± 0.054 | 0.469 ± 0.030 |
| Intel-only (section 4) / rules | 0.658 ± 0.043 | 0.693 ± 0.034 | 0.675 ± 0.037 | 0.038 ± 0.003 | 1.000 ± 0.000 | 0.091 ± 0.030 | 0.907 ± 0.015 |
| Intel-only (section 4) / rules + model | 0.097 ± 0.007 | 0.923 ± 0.011 | 0.176 ± 0.012 | 0.897 ± 0.002 | 1.000 ± 0.000 | 0.806 ± 0.036 | 0.951 ± 0.017 |

## Test 2, Model by sensor type

| | positive_share | precision | recall | f1 | false_alarms | pr_auc |
|---|---|---|---|---|---|---|
| short-window / all | 0.095 ± 0.006 | 0.999 ± 0.002 | 0.732 ± 0.039 | 0.845 ± 0.026 | 0.000 ± 0.000 | 0.939 ± 0.004 |
| short-window / water_level | 0.095 ± 0.010 | 0.995 ± 0.009 | 0.691 ± 0.056 | 0.815 ± 0.042 | 0.000 ± 0.001 | 0.906 ± 0.019 |
| short-window / rainfall | 0.083 ± 0.016 | 1.000 ± 0.000 | 0.654 ± 0.096 | 0.788 ± 0.073 | 0.000 ± 0.000 | 0.949 ± 0.020 |
| short-window / temperature | 0.092 ± 0.009 | 1.000 ± 0.000 | 0.796 ± 0.096 | 0.884 ± 0.061 | 0.000 ± 0.000 | 0.963 ± 0.006 |
| short-window / traffic_flow | 0.109 ± 0.003 | 1.000 ± 0.000 | 0.773 ± 0.022 | 0.872 ± 0.014 | 0.000 ± 0.000 | 0.974 ± 0.009 |
| Intel-only (section 4) / all | 0.095 ± 0.006 | 0.071 ± 0.004 | 0.640 ± 0.026 | 0.127 ± 0.007 | 0.882 ± 0.003 | 0.108 ± 0.009 |
| Intel-only (section 4) / water_level | 0.095 ± 0.010 | 0.058 ± 0.012 | 0.366 ± 0.043 | 0.101 ± 0.018 | 0.620 ± 0.014 | 0.072 ± 0.010 |
| Intel-only (section 4) / rainfall | 0.083 ± 0.016 | 0.062 ± 0.004 | 0.714 ± 0.093 | 0.113 ± 0.005 | 0.972 ± 0.004 | 0.105 ± 0.038 |
| Intel-only (section 4) / temperature | 0.092 ± 0.009 | 0.073 ± 0.010 | 0.737 ± 0.031 | 0.132 ± 0.017 | 0.958 ± 0.007 | 0.125 ± 0.029 |
| Intel-only (section 4) / traffic_flow | 0.109 ± 0.003 | 0.085 ± 0.005 | 0.746 ± 0.052 | 0.153 ± 0.010 | 0.980 ± 0.007 | 0.130 ± 0.024 |

## Test 2, Share flagged among windows without a value fault

| | model | rules |
|---|---|---|
| short-window / clean | 0.000 ± 0.000 | 0.037 ± 0.003 |
| short-window / duplicate | 0.000 ± 0.000 | 0.029 ± 0.018 |
| short-window / replayed | 0.000 ± 0.000 | 0.067 ± 0.040 |
| short-window / out_of_order | 0.000 ± 0.000 | 0.036 ± 0.015 |
| short-window / packet_gap | 0.004 ± 0.006 | 0.026 ± 0.024 |
| Intel-only (section 4) / clean | 0.884 ± 0.003 | 0.037 ± 0.003 |
| Intel-only (section 4) / duplicate | 0.842 ± 0.049 | 0.029 ± 0.018 |
| Intel-only (section 4) / replayed | 0.867 ± 0.029 | 0.067 ± 0.040 |
| Intel-only (section 4) / out_of_order | 0.819 ± 0.017 | 0.036 ± 0.015 |
| Intel-only (section 4) / packet_gap | 0.948 ± 0.017 | 0.026 ± 0.024 |

## Test 2, Model threshold sweep, all sensor types

| | precision | recall | f1 | false_alarms |
|---|---|---|---|---|
| short-window / 0.1 | 0.841 ± 0.017 | 0.890 ± 0.010 | 0.865 ± 0.011 | 0.018 ± 0.001 |
| short-window / 0.2 | 0.893 ± 0.014 | 0.883 ± 0.011 | 0.888 ± 0.007 | 0.011 ± 0.001 |
| short-window / 0.3 | 0.920 ± 0.016 | 0.882 ± 0.009 | 0.901 ± 0.009 | 0.008 ± 0.001 |
| short-window / 0.4 | 0.936 ± 0.010 | 0.878 ± 0.005 | 0.906 ± 0.007 | 0.006 ± 0.001 |
| short-window / 0.5 | 0.950 ± 0.015 | 0.873 ± 0.010 | 0.910 ± 0.011 | 0.005 ± 0.001 |
| short-window / 0.6 | 0.961 ± 0.014 | 0.869 ± 0.009 | 0.913 ± 0.009 | 0.004 ± 0.001 |
| short-window / 0.7 | 0.971 ± 0.013 | 0.868 ± 0.010 | 0.917 ± 0.010 | 0.003 ± 0.001 |
| short-window / 0.8 | 0.982 ± 0.010 | 0.862 ± 0.016 | 0.918 ± 0.010 | 0.002 ± 0.001 |
| short-window / 0.9 | 0.989 ± 0.008 | 0.855 ± 0.021 | 0.917 ± 0.014 | 0.001 ± 0.001 |
| Intel-only (section 4) / 0.1 | 0.086 ± 0.006 | 0.893 ± 0.004 | 0.158 ± 0.010 | 0.989 ± 0.002 |
| Intel-only (section 4) / 0.2 | 0.078 ± 0.006 | 0.772 ± 0.028 | 0.141 ± 0.009 | 0.961 ± 0.002 |
| Intel-only (section 4) / 0.3 | 0.074 ± 0.005 | 0.714 ± 0.023 | 0.134 ± 0.008 | 0.936 ± 0.004 |
| Intel-only (section 4) / 0.4 | 0.072 ± 0.005 | 0.671 ± 0.027 | 0.129 ± 0.009 | 0.912 ± 0.006 |
| Intel-only (section 4) / 0.5 | 0.071 ± 0.004 | 0.640 ± 0.026 | 0.127 ± 0.007 | 0.882 ± 0.003 |
| Intel-only (section 4) / 0.6 | 0.069 ± 0.004 | 0.603 ± 0.027 | 0.124 ± 0.007 | 0.852 ± 0.006 |
| Intel-only (section 4) / 0.7 | 0.068 ± 0.005 | 0.562 ± 0.026 | 0.121 ± 0.008 | 0.813 ± 0.003 |
| Intel-only (section 4) / 0.8 | 0.063 ± 0.007 | 0.476 ± 0.024 | 0.112 ± 0.011 | 0.739 ± 0.002 |
| Intel-only (section 4) / 0.9 | 0.051 ± 0.003 | 0.303 ± 0.000 | 0.088 ± 0.005 | 0.589 ± 0.011 |
```

## 4. Caveats

- **One threshold for sources that score differently.** Grid windows are z-scored
  inside each window (grid frequency has no range), generator windows are scaled by
  their range; `has_range`, `sample_count` (20 or 200), the spatial columns (0 on grid,
  which has no locations) and `mean` (always 0 when z-scored) all tell the sources
  apart. The model can learn one rule per source, which the unseen-source rows suggest
  it does, and a pooled threshold fits the easiest source best.
- **The generator test is not independent.** The generator now trains, and every run
  follows the same per-type waves (seeds change only offsets and noise), so the 50
  training runs are near-repeats of the tested ones. Test 2 and 3's near-perfect scores
  say little about new sensors; the unseen-source row (PR-AUC 0.106) is the honest one.
- **Packet counters never train.** Every training window is free of packet problems,
  so `duplicate_count` and the other counters are always 0 there. Test 2 shows the
  model does not react to them (0-0.4 % of packet-problem windows flagged), but it has
  learned nothing from them.
- **The spoof check cannot run on grid** (no ranges, no locations). On the generator it
  runs on every window and never fires: the injected spoofs (3-6 normal spreads) stay
  far below its fixed 0.2 range-delta.
- **The 100 ms data is four stations** recorded in 2019; the 1 s data 25 stations.
- **#66 noise cleaning** would smooth exactly the `noise`, `spike` and `oscillation`
  faults this model is for; the per-kind recall here is the baseline #66's filters are
  compared against.

## 5. What next

1. **Find which cause makes the threshold too strict** (record the validation metrics
   per source, and score the validation windows with the refitted model too), then pick
   a threshold per source (or per normalization path) on that source's own validation
   windows, or by a false-alarm budget on grid validation. The 0.5 rows show the room:
   87-99 % recall of spikes, noise and oscillations at 5-12 % false alarms.
2. **Order readings by `packet_order` within a second in `PreProcess`** (and spread them
   over it) before the model is wired to the Twin: whole-second timestamps nearly halve
   the PR-AUC on 100 ms data.
3. **Generalization to new sources** is the open problem for the live stream; the
   relative features of section 7 (type-noise scaling, neighbour fusion) helped on
   unseen types there and are the first thing to try here.
4. Tune XGBoost on the validation split (section 7: 300 trees of depth 8 added about
   0.05 PR-AUC on Intel Lab).
5. A 60 s window (the lead allows 20-60 s) needs the live buffer changed first.
6. When wiring, record the window length in `meta.json`, so a detector cannot be
   loaded for windows it was not trained on.
7. #66: test the noise filters against these per-kind recalls and false alarms.
