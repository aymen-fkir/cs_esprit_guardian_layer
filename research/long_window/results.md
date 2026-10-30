# Long-window model: anomalies that build up over hours (#96, part 2)

## 1. Question

#13 split anomaly detection into a short-window model (20 s, the live stream; part 1,
`research/short_window/results.md`) and a long-window model (hours, read from the
database). This is the long one: a model for the 19 slow sources (one reading every
24 s or slower), whose faults (a stuck value, a drift) build up over hours and do not
show in a 20 s window. It is compared with the model those sensors got before this
change (section 4 of `research/research.ipynb`, Intel Lab only, on 20 s windows), with
the features of part 1 alone, and with the other model families of section 3.

**Short answer.**

- **The target is met at 24 h, not at 6 h.** At 24 h the model raises 0.010 false
  alarms per sensor-day on clean held-out windows (budget 0.04, one per sensor per 25
  days) at a held-out PR-AUC of 0.951. The part 1 features alone reach 0.923, and the
  Intel-only model 0.125. At 6 h it raises 0.047 false alarms per sensor-day, over
  budget, at PR-AUC 0.861.
- **The settings keep 24 h** (`long_window.window_seconds: [86400.0]`). A fault is
  then seen at most 24 h plus the job interval after it starts.
- **The new features help with stuck values and drift.** Recall on stuck values goes
  from 0.453 to 0.653 and on drift from 0.620 to 0.742 against the part 1 features
  alone. The longest flat run carries the stuck recall, and the neighbour slope the
  drift recall and part of the false-alarm rate. The trend-vs-scatter ratio adds
  nothing measurable (PR-AUC 0.953 without it).
- **On real faults it finds nothing (Intel batteries, Bellinge flags).** It flags
  them at the rate it flags clean windows (Intel 0.039 vs 0.038, Bellinge 0.033 vs
  0.034). The recall above is on injected faults.
- **Two sources are over budget on their own.** Pooled, the false alarms are within
  budget; per source, `array_of_things` (0.108 per sensor-day) and `uk_flood`
  (0.048) are not. As an unseen source, `array_of_things` does worst (PR-AUC 0.344,
  0.230 false alarms per sensor-day).
- **The model those sensors got before cannot work on a 20 s window** (test 5). A
  slow sensor has 1.000-1.069 readings in a live 20 s window and never the 4 that
  section 4's features need.
- **XGBoost stays the best family.** On the long features, binary XGBoost scores a
  PR-AUC of 0.948, against 0.500 for logistic regression, 0.199 for Isolation Forest
  and 0.141 for LOF.
- **Latency:** 4.5 ms per sensor-day (p50), features and model included: 689 ms for
  one 24 h window of 153 Intel Lab sensors (295,497 readings).
- **Recommendation:** ship `LongAnomalyDetector` with the 24 h model once a batch job
  reads 24 h of readings from the database. The open limits are real faults, the two
  sources over budget, and drift that takes weeks (section 5).

## 2. Setup

- **Data.** The 19 slow sources: `array_of_things`, `beijing`, `bellinge`,
  `chicago_beach`, `emergency_calls`, `ett`, `intel_lab`, `jena`, `melbourne`, `nab`,
  `noaa_tides`, `sensor_community`, `traffic_speeds`, `uci_air_quality`,
  `uci_household`, `uci_load`, `uk_flood`, `uk_traffic`, `usgs`. No grid frequency
  (part 1's data) and no Twin data.
  - Array of Things is read in 24 h blocks, one every 1,801 h (about 10 days of the
    source; `long_injection.sample_every_hours`). The others are read whole.
- **Windows.** 6 h and 24 h of time, non-overlapping.
  - In each window, a sensor's readings are averaged into 300 s buckets
    (`grid_seconds`). A sensor slower than that gets buckets of its own period
    instead, so a series has the same shape at any rate.
  - A sensor needs 6 filled buckets (`min_grid_points`); rows with fewer are dropped,
    as `LongAnomalyDetector` drops them.
- **Kinds.** 10 % of the eligible sensor-windows get a fault, sized by each type's
  within-window spread as in part 1:
  - `stuck` and `drift`, labelled `sensor_malfunction`;
  - `sine`, `ramp`, `pattern` and `uniform`, labelled `not_sensor_data`.
  - Spike, noise and oscillation are left to part 1: the bucket means smooth them
    away.
- **Features** (`LongPreProcess`, 21 `lw_` keys). Part 1's features run on the grid:
  robust z, shape and `haar` decoupling. Four keys are new:
  - `lw_trend_scatter_ratio`: the line's change over the window, over the spread
    around the line;
  - `lw_flat_run_share`: the longest run of equal values, as a share of the window;
  - `lw_neighbour_slope_delta` and `lw_neighbor_count`: the sensor's slope minus the
    median slope of the other sensors in its cluster, and how many there are.
    Weather moves a whole cluster; a drifting sensor moves alone.
- **Split** (per source, by time). The first 70 % of the windows train, and the last
  20 % of those validate (they pick the thresholds). One window of gap before each
  later part keeps any stretch of signal on one side only.

  | window | rows | training | validation | test |
  |---|---|---|---|---|
  | 6 h | 3,697,491 | 1,993,222 | 505,700 | 1,092,708 |
  | 24 h | 941,239 | 506,393 | 134,280 | 282,489 |

  The counts are the same for every seed; the rows dropped by the gaps make up the
  difference.
- **Model.** Section 4's `BaselineModel.fit` (XGBoost, classes `sensor_malfunction`
  and `not_sensor_data`) on the 21 `lw_` keys.
  - Threshold: the best validation F1 among the thresholds that keep clean windows
    within 0.04 false alarms per sensor-day.
  - The threshold is pooled over all sources. A per-rate threshold is added only
    where a reading rate misses the budget at the pooled one: at 24 h, 1, 0 and 0
    rates over seeds 0-2; at 6 h, 6, 5 and 8.
  - Pooled thresholds: 24 h 0.938, 0.943 and 0.948; 6 h 0.923, 0.925 and 0.923.
  - The seed-0 model is saved to `models/long_window/{6h,24h}/` with `metrics.json`.
- **Numbers** are mean ± sample sd over injection seeds 0-2.
  - A cell marked "(2 seeds)" or "(1 seed)" averages only the seeds that had test
    windows of that kind; n/a means no seed had any.
  - Run time: 4.1 h for 6 h windows and 6.6 h for 24 h, 19 sources and 3 seeds each.
- **The Intel-only model** is section 4's, retrained on the current code: the
  2026-10-11 local copy was a binary model that the current `BaselineModel` refuses
  to load. It scores section 4's columns of the same long windows (comparisons, tests
  2-3) and live 20 s windows (test 5).

## 3. Results

### 3.1 Target

| window | clean false alarms / sensor-day | PR-AUC | PR-AUC gain over reuse only | PR-AUC gain over Intel-only | met |
|---|---|---|---|---|---|
| 6 h | 0.047 | 0.861 | 0.045 | 0.756 | no |
| 24 h | 0.010 | 0.951 | 0.028 | 0.826 | yes |

The target (spec section 5) is at most 0.04 false alarms per sensor-day on clean
held-out windows, and a held-out PR-AUC above both the reuse-only model and the
Intel-only model.

### 3.2 Comparisons, all held-out windows, 24 h

- `reuse only`: part 1's features on the grid, without the four new keys.
- `without ...`: one new feature dropped.
- `Intel-only (section 4)`: the model the slow sensors got before.
- `family: ...`: section 3's families fitted on the same rows. Each uses its own
  threshold rule, not the budget.

| | precision | recall | PR-AUC | false alarms / sensor-day | stuck | drift | sine | ramp | pattern | uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| long-window | 0.909 ± 0.014 | 0.873 ± 0.007 | 0.951 ± 0.001 | 0.010 ± 0.002 | 0.653 ± 0.021 | 0.742 ± 0.012 | 0.972 ± 0.005 | 0.995 ± 0.000 | 0.947 ± 0.005 | 0.910 ± 0.004 |
| reuse only | 0.913 ± 0.004 | 0.818 ± 0.002 | 0.923 ± 0.001 | 0.009 ± 0.000 | 0.453 ± 0.008 | 0.620 ± 0.014 | 0.969 ± 0.002 | 0.994 ± 0.000 | 0.945 ± 0.004 | 0.899 ± 0.005 |
| without trend vs scatter | 0.911 ± 0.015 | 0.871 ± 0.007 | 0.953 ± 0.001 | 0.009 ± 0.002 | 0.658 ± 0.013 | 0.729 ± 0.017 | 0.970 ± 0.002 | 0.994 ± 0.001 | 0.947 ± 0.004 | 0.910 ± 0.012 |
| without flat run | 0.916 ± 0.007 | 0.837 ± 0.005 | 0.933 ± 0.002 | 0.008 ± 0.001 | 0.480 ± 0.018 | 0.711 ± 0.012 | 0.966 ± 0.003 | 0.994 ± 0.001 | 0.946 ± 0.004 | 0.894 ± 0.005 |
| without neighbour slope | 0.876 ± 0.020 | 0.864 ± 0.013 | 0.938 ± 0.000 | 0.013 ± 0.003 | 0.659 ± 0.033 | 0.684 ± 0.028 | 0.975 ± 0.005 | 0.995 ± 0.002 | 0.947 ± 0.004 | 0.908 ± 0.012 |
| Intel-only (section 4) | 0.120 ± 0.001 | 0.875 ± 0.001 | 0.125 ± 0.001 | 0.697 ± 0.001 | 0.685 ± 0.006 | 0.987 ± 0.002 | 0.839 ± 0.004 | 0.757 ± 0.004 | 0.969 ± 0.001 | 1.000 ± 0.000 |
| family: isolation_forest | 0.225 ± 0.016 | 0.247 ± 0.017 | 0.199 ± 0.006 | 0.092 ± 0.003 | 0.519 ± 0.019 | 0.030 ± 0.010 | 0.087 ± 0.011 | 0.317 ± 0.118 | 0.528 ± 0.052 | 0.032 ± 0.017 |
| family: lof | 0.172 ± 0.006 | 0.315 ± 0.013 | 0.141 ± 0.005 | 0.164 ± 0.004 | 0.388 ± 0.019 | 0.367 ± 0.019 | 0.154 ± 0.008 | 0.358 ± 0.053 | 0.572 ± 0.043 | 0.058 ± 0.007 |
| family: xgboost | 0.707 ± 0.004 | 0.945 ± 0.002 | 0.948 ± 0.001 | 0.042 ± 0.001 | 0.814 ± 0.004 | 0.906 ± 0.008 | 0.993 ± 0.001 | 0.998 ± 0.001 | 0.967 ± 0.001 | 0.980 ± 0.005 |
| family: logistic_regression | 0.260 ± 0.001 | 0.700 ± 0.002 | 0.500 ± 0.003 | 0.217 ± 0.000 | 0.470 ± 0.017 | 0.278 ± 0.007 | 0.751 ± 0.007 | 0.912 ± 0.010 | 0.918 ± 0.002 | 0.857 ± 0.002 |

### 3.3 Comparisons, all held-out windows, 6 h

| | precision | recall | PR-AUC | false alarms / sensor-day | stuck | drift | sine | ramp | pattern | uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| long-window | 0.869 ± 0.009 | 0.710 ± 0.007 | 0.861 ± 0.001 | 0.047 ± 0.004 | 0.576 ± 0.005 | 0.436 ± 0.020 | 0.830 ± 0.002 | 0.984 ± 0.003 | 0.891 ± 0.001 | 0.530 ± 0.025 |
| reuse only | 0.848 ± 0.002 | 0.646 ± 0.001 | 0.817 ± 0.001 | 0.050 ± 0.001 | 0.415 ± 0.002 | 0.325 ± 0.004 | 0.809 ± 0.002 | 0.977 ± 0.002 | 0.863 ± 0.004 | 0.464 ± 0.004 |
| without trend vs scatter | 0.862 ± 0.003 | 0.706 ± 0.002 | 0.859 ± 0.001 | 0.049 ± 0.001 | 0.580 ± 0.002 | 0.435 ± 0.008 | 0.825 ± 0.005 | 0.984 ± 0.001 | 0.882 ± 0.001 | 0.516 ± 0.012 |
| without flat run | 0.862 ± 0.003 | 0.692 ± 0.001 | 0.847 ± 0.000 | 0.048 ± 0.002 | 0.434 ± 0.008 | 0.441 ± 0.008 | 0.833 ± 0.004 | 0.983 ± 0.002 | 0.892 ± 0.002 | 0.543 ± 0.007 |
| without neighbour slope | 0.848 ± 0.002 | 0.669 ± 0.001 | 0.833 ± 0.001 | 0.052 ± 0.001 | 0.554 ± 0.006 | 0.333 ± 0.005 | 0.808 ± 0.004 | 0.975 ± 0.002 | 0.867 ± 0.003 | 0.470 ± 0.004 |
| Intel-only (section 4) | 0.109 ± 0.000 | 0.892 ± 0.001 | 0.105 ± 0.001 | 3.158 ± 0.000 | 0.575 ± 0.004 | 0.991 ± 0.001 | 0.918 ± 0.002 | 0.862 ± 0.002 | 0.976 ± 0.000 | 1.000 ± 0.000 |
| family: isolation_forest | 0.219 ± 0.028 | 0.241 ± 0.032 | 0.158 ± 0.004 | 0.371 ± 0.012 | 0.433 ± 0.023 | 0.071 ± 0.022 | 0.050 ± 0.008 | 0.513 ± 0.212 | 0.364 ± 0.087 | 0.036 ± 0.020 |
| family: lof | 0.177 ± 0.009 | 0.246 ± 0.013 | 0.134 ± 0.006 | 0.497 ± 0.020 | 0.378 ± 0.027 | 0.173 ± 0.032 | 0.151 ± 0.016 | 0.345 ± 0.059 | 0.407 ± 0.029 | 0.039 ± 0.003 |
| family: xgboost | 0.538 ± 0.003 | 0.884 ± 0.001 | 0.866 ± 0.000 | 0.328 ± 0.005 | 0.771 ± 0.004 | 0.687 ± 0.006 | 0.969 ± 0.002 | 0.999 ± 0.000 | 0.978 ± 0.001 | 0.888 ± 0.001 |
| family: logistic_regression | 0.194 ± 0.000 | 0.604 ± 0.000 | 0.443 ± 0.000 | 1.085 ± 0.003 | 0.413 ± 0.004 | 0.317 ± 0.004 | 0.801 ± 0.002 | 0.727 ± 0.001 | 0.917 ± 0.002 | 0.430 ± 0.003 |

### 3.4 Test 1, held-out windows per source, 24 h

| | precision | recall | PR-AUC | false alarms / sensor-day | stuck | drift | sine | ramp | pattern | uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| array_of_things | 0.300 ± 0.027 | 0.571 ± 0.024 | 0.411 ± 0.033 | 0.108 ± 0.021 | 0.645 ± 0.057 | 0.520 ± 0.026 | 0.680 ± 0.052 | 0.948 ± 0.019 | 0.434 ± 0.074 | 0.212 ± 0.074 |
| beijing | 0.926 ± 0.009 | 0.830 ± 0.017 | 0.941 ± 0.004 | 0.007 ± 0.001 | 0.437 ± 0.037 | 0.657 ± 0.040 | 0.986 ± 0.002 | 0.999 ± 0.001 | 0.978 ± 0.007 | 0.881 ± 0.009 |
| bellinge | 0.713 ± 0.064 | 0.733 ± 0.063 | 0.819 ± 0.011 | 0.034 ± 0.015 | 0.495 ± 0.126 | 0.595 ± 0.158 | 0.776 ± 0.093 | 0.939 ± 0.006 | 0.778 ± 0.014 | 0.794 ± 0.019 |
| chicago_beach | 0.916 ± 0.015 | 0.778 ± 0.004 | 0.902 ± 0.003 | 0.007 ± 0.001 | 0.370 ± 0.040 | 0.595 ± 0.032 | 0.959 ± 0.009 | 0.989 ± 0.005 | 0.987 ± 0.003 | 0.645 ± 0.015 |
| emergency_calls | 1.000 ± 0.000 | 0.716 ± 0.093 | 0.981 ± 0.022 | 0.000 ± 0.000 | 0.389 ± 0.347 | 0.333 ± 0.289 | 0.667 ± 0.289 | 1.000 ± 0.000 (2 seeds) | 0.722 ± 0.255 | 1.000 ± 0.000 |
| ett | 0.915 ± 0.025 | 0.860 ± 0.027 | 0.952 ± 0.009 | 0.009 ± 0.003 | 0.577 ± 0.097 | 0.638 ± 0.046 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.987 ± 0.022 |
| intel_lab | 0.655 ± 0.037 | 0.615 ± 0.060 | 0.717 ± 0.033 | 0.038 ± 0.011 | 0.593 ± 0.116 | 0.542 ± 0.172 | 0.690 ± 0.106 | 1.000 ± 0.000 | 0.197 ± 0.070 | 0.625 ± 0.152 |
| jena | 0.933 ± 0.012 | 0.863 ± 0.004 | 0.940 ± 0.008 | 0.007 ± 0.001 | 0.515 ± 0.174 | 0.592 ± 0.068 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.939 ± 0.055 | 1.000 ± 0.000 |
| melbourne | 0.964 ± 0.012 | 0.886 ± 0.016 | 0.968 ± 0.003 | 0.004 ± 0.001 | 0.523 ± 0.052 | 0.868 ± 0.013 | 0.987 ± 0.009 | 0.997 ± 0.001 | 0.937 ± 0.019 | 0.971 ± 0.009 |
| nab | 0.550 ± 0.180 | 0.356 ± 0.171 | 0.651 ± 0.075 | 0.032 ± 0.022 | 0.167 ± 0.289 | 1.000 ± 0.000 (2 seeds) | 0.333 ± 0.577 | 1.000 (1 seed) | 0.000 (1 seed) | 0.000 ± 0.000 |
| noaa_tides | 1.000 ± 0.000 | 0.856 ± 0.155 | 0.994 ± 0.007 | 0.000 ± 0.000 | 0.917 ± 0.144 | 0.500 ± 0.707 (2 seeds) | 1.000 ± 0.000 | 1.000 (1 seed) | 1.000 ± 0.000 | 0.800 ± 0.346 |
| sensor_community | 0.756 ± 0.101 | 0.482 ± 0.080 | 0.730 ± 0.065 | 0.018 ± 0.006 | 0.389 ± 0.255 | 0.435 ± 0.163 | 0.454 ± 0.135 | 0.970 ± 0.052 | 0.311 ± 0.201 | 0.478 ± 0.135 |
| traffic_speeds | 0.976 ± 0.025 | 0.899 ± 0.033 | 0.981 ± 0.009 | 0.003 ± 0.003 | 0.507 ± 0.108 | 0.946 ± 0.031 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.960 ± 0.025 | 0.980 ± 0.018 |
| uci_air_quality | 0.975 ± 0.015 | 0.673 ± 0.043 | 0.913 ± 0.010 | 0.002 ± 0.001 | 0.308 ± 0.143 | 0.137 ± 0.017 | 0.989 ± 0.019 | 1.000 ± 0.000 | 0.978 ± 0.038 | 0.713 ± 0.125 |
| uci_household | 0.964 ± 0.039 | 0.856 ± 0.070 | 0.958 ± 0.013 | 0.004 ± 0.005 | 0.433 ± 0.186 | 0.810 ± 0.123 | 0.888 ± 0.040 | 1.000 ± 0.000 | 0.987 ± 0.022 | 1.000 ± 0.000 |
| uci_load | 0.984 ± 0.002 | 0.935 ± 0.004 | 0.988 ± 0.001 | 0.002 ± 0.000 | 0.835 ± 0.015 | 0.798 ± 0.011 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.977 ± 0.002 | 0.997 ± 0.001 |
| uk_flood | 0.673 ± 0.026 | 0.902 ± 0.014 | 0.913 ± 0.008 | 0.048 ± 0.007 | 0.561 ± 0.034 | 0.836 ± 0.018 | 0.996 ± 0.007 | 1.000 ± 0.000 | 0.978 ± 0.026 | 0.973 ± 0.016 |
| uk_traffic | 1.000 ± 0.000 | 0.874 ± 0.101 | 0.968 ± 0.031 | 0.000 ± 0.000 | 0.533 ± 0.503 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.889 ± 0.192 | 1.000 ± 0.000 |
| usgs | 0.667 ± 0.577 | 0.583 ± 0.520 | 0.917 ± 0.144 | 0.000 ± 0.000 | 0.000 ± 0.000 (2 seeds) | 1.000 (1 seed) | n/a | 1.000 ± 0.000 (2 seeds) | 1.000 (1 seed) | 0.000 (1 seed) |

### 3.5 Test 2, real faults, 24 h

`flagged` is the share of a source's windows with a real fault that are flagged.
`clean test windows flagged` is the same share over that source's clean test windows.

- Intel Lab: low battery voltage, or a value outside its physical range.
- Bellinge: the dataset's quality flags.

| | windows | flagged | clean test windows flagged |
|---|---|---|---|
| bellinge / long-window | 3158.000 ± 0.000 | 0.033 ± 0.014 | 0.034 ± 0.015 |
| bellinge / Intel-only (section 4) | 3158.000 ± 0.000 | 0.436 ± 0.001 | 0.707 ± 0.001 |
| intel_lab / long-window | 2019.000 ± 0.000 | 0.039 ± 0.010 | 0.038 ± 0.011 |
| intel_lab / Intel-only (section 4) | 2019.000 ± 0.000 | 0.266 ± 0.000 | 0.000 ± 0.000 |

### 3.6 Test 3, events, 24 h

The windows of a real event: flood days in `emergency_calls` and NAB's labelled
events. Events are not sensor faults, so a low `flagged` is right here.

| | windows | flagged | clean test windows flagged |
|---|---|---|---|
| emergency_calls / long-window | 28.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| emergency_calls / Intel-only (section 4) | 28.000 ± 0.000 | 0.607 ± 0.000 | 0.569 ± 0.017 |
| nab / long-window | 27.000 ± 0.000 | 0.074 ± 0.064 | 0.032 ± 0.022 |
| nab / Intel-only (section 4) | 27.000 ± 0.000 | 0.889 ± 0.000 | 0.903 ± 0.051 |

### 3.7 Test 4, unseen source, 24 h

Each source is left out of training in turn and scored on its held-out windows at the
pooled threshold of the others. A new source has no reading rate of its own.

| | precision | recall | PR-AUC | false alarms / sensor-day | stuck | drift | sine | ramp | pattern | uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| array_of_things | 0.180 ± 0.011 | 0.635 ± 0.032 | 0.344 ± 0.038 | 0.230 ± 0.004 | 0.672 ± 0.012 | 0.709 ± 0.016 | 0.670 ± 0.034 | 0.956 ± 0.025 | 0.066 ± 0.012 | 0.772 ± 0.037 |
| beijing | 0.918 ± 0.016 | 0.713 ± 0.015 | 0.900 ± 0.004 | 0.007 ± 0.002 | 0.410 ± 0.053 | 0.389 ± 0.023 | 0.980 ± 0.004 | 0.999 ± 0.002 | 0.975 ± 0.006 | 0.485 ± 0.016 |
| bellinge | 0.498 ± 0.020 | 0.667 ± 0.016 | 0.633 ± 0.029 | 0.074 ± 0.006 | 0.384 ± 0.019 | 0.442 ± 0.050 | 0.734 ± 0.043 | 0.921 ± 0.005 | 0.778 ± 0.036 | 0.715 ± 0.038 |
| chicago_beach | 0.752 ± 0.028 | 0.824 ± 0.012 | 0.860 ± 0.005 | 0.028 ± 0.005 | 0.360 ± 0.012 | 0.642 ± 0.004 | 0.962 ± 0.004 | 0.990 ± 0.003 | 0.986 ± 0.005 | 0.865 ± 0.014 |
| emergency_calls | 1.000 ± 0.000 | 0.741 ± 0.094 | 0.971 ± 0.032 | 0.000 ± 0.000 | 0.389 ± 0.347 | 0.500 ± 0.500 | 0.667 ± 0.289 | 1.000 ± 0.000 (2 seeds) | 0.722 ± 0.255 | 1.000 ± 0.000 |
| ett | 0.774 ± 0.026 | 0.890 ± 0.025 | 0.943 ± 0.009 | 0.030 ± 0.003 | 0.618 ± 0.081 | 0.755 ± 0.048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.994 ± 0.011 |
| intel_lab | 0.522 ± 0.091 | 0.434 ± 0.018 | 0.519 ± 0.058 | 0.047 ± 0.013 | 0.574 ± 0.128 | 0.183 ± 0.080 | 0.313 ± 0.120 | 0.944 ± 0.053 | 0.000 ± 0.000 | 0.548 ± 0.081 |
| jena | 0.885 ± 0.045 | 0.829 ± 0.036 | 0.921 ± 0.010 | 0.012 ± 0.007 | 0.513 ± 0.111 | 0.434 ± 0.241 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.939 ± 0.055 | 0.966 ± 0.059 |
| melbourne | 0.889 ± 0.014 | 0.826 ± 0.025 | 0.929 ± 0.003 | 0.011 ± 0.002 | 0.506 ± 0.055 | 0.669 ± 0.041 | 0.927 ± 0.016 | 0.976 ± 0.006 | 0.878 ± 0.033 | 0.977 ± 0.011 |
| nab | 0.300 ± 0.265 | 0.300 ± 0.265 | 0.547 ± 0.174 | 0.052 ± 0.011 | 0.167 ± 0.289 | 0.500 ± 0.707 (2 seeds) | 0.333 ± 0.577 | 1.000 (1 seed) | 0.000 (1 seed) | 0.000 ± 0.000 |
| noaa_tides | 1.000 ± 0.000 | 0.800 ± 0.161 | 0.984 ± 0.016 | 0.000 ± 0.000 | 0.917 ± 0.144 | 0.000 ± 0.000 (2 seeds) | 1.000 ± 0.000 | 1.000 (1 seed) | 1.000 ± 0.000 | 0.733 ± 0.462 |
| sensor_community | 0.765 ± 0.097 | 0.505 ± 0.073 | 0.730 ± 0.065 | 0.018 ± 0.006 | 0.333 ± 0.289 | 0.509 ± 0.264 | 0.454 ± 0.135 | 0.970 ± 0.052 | 0.344 ± 0.150 | 0.515 ± 0.079 |
| traffic_speeds | 0.797 ± 0.036 | 0.659 ± 0.081 | 0.853 ± 0.022 | 0.020 ± 0.006 | 0.374 ± 0.075 | 0.334 ± 0.109 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.577 ± 0.201 | 0.700 ± 0.386 |
| uci_air_quality | 1.000 ± 0.000 | 0.635 ± 0.029 | 0.891 ± 0.018 | 0.000 ± 0.000 | 0.207 ± 0.105 | 0.072 ± 0.056 | 0.978 ± 0.037 | 1.000 ± 0.000 | 0.978 ± 0.038 | 0.679 ± 0.085 |
| uci_household | 0.966 ± 0.040 | 0.788 ± 0.006 | 0.933 ± 0.030 | 0.003 ± 0.004 | 0.205 ± 0.044 | 0.620 ± 0.179 | 0.884 ± 0.013 | 1.000 ± 0.000 | 0.987 ± 0.022 | 1.000 ± 0.000 |
| uci_load | 0.901 ± 0.002 | 0.759 ± 0.020 | 0.921 ± 0.014 | 0.009 ± 0.000 | 0.480 ± 0.045 | 0.129 ± 0.085 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.977 ± 0.002 | 0.964 ± 0.025 |
| uk_flood | 0.639 ± 0.045 | 0.910 ± 0.010 | 0.913 ± 0.008 | 0.056 ± 0.013 | 0.590 ± 0.029 | 0.848 ± 0.004 | 0.996 ± 0.007 | 1.000 ± 0.000 | 0.978 ± 0.026 | 0.984 ± 0.006 |
| uk_traffic | 1.000 ± 0.000 | 0.874 ± 0.101 | 0.961 ± 0.047 | 0.000 ± 0.000 | 0.533 ± 0.503 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.889 ± 0.192 | 1.000 ± 0.000 |
| usgs | 0.667 ± 0.577 | 0.667 ± 0.577 | 0.776 ± 0.389 | 0.000 ± 0.000 | 0.500 ± 0.707 (2 seeds) | 1.000 (1 seed) | n/a | 1.000 ± 0.000 (2 seeds) | 1.000 (1 seed) | 0.000 (1 seed) |

### 3.8 Test 5, the Intel-only model on live 20 s windows

24 h of each slow source from its time cut, in the live 20 s windows the slow sensors
went through before this change. There is one run: no faults are injected, since a
window of one reading has no within-window spread to size a fault by.

- `false_alarms`: the share of clean windows the Intel-only model flags.
- No window holds 4 readings or more (`min_samples`), so that model's shape features
  never see a whole series. That is why the slow sensors move to the long-window
  model.

| | windows | readings / window | false_alarms |
|---|---|---|---|
| array_of_things | 9890.000 | 1.013 | 0.005 |
| beijing | 3167.000 | 1.000 | 0.000 |
| bellinge | 11148.000 | 1.000 | 0.000 |
| chicago_beach | 375.000 | 1.000 | 0.000 |
| emergency_calls | 20160.000 | 1.000 | 0.000 |
| ett | 1152.000 | 1.000 | 0.000 |
| intel_lab | 129747.000 | 1.069 | 0.000 |
| jena | 1152.000 | 1.000 | 0.000 |
| melbourne | 8331.000 | 1.012 | 0.004 |
| nab | 1072.000 | 1.004 | 0.001 |
| noaa_tides | 2400.000 | 1.000 | 0.000 |
| sensor_community | 175376.000 | 1.024 | 0.005 |
| traffic_speeds | 3765.000 | 1.039 | 0.008 |
| uci_air_quality | 262.000 | 1.000 | 0.000 |
| uci_household | 8634.000 | 1.000 | 0.000 |
| uci_load | 33696.000 | 1.000 | 0.000 |
| uk_flood | 406113.000 | 1.005 | 0.003 |
| uk_traffic | 1920.000 | 1.000 | 0.000 |
| usgs | 864.000 | 1.000 | 0.000 |

### 3.9 Latency

`process_long_window` and `LongAnomalyDetector.predict_features` on the fullest Intel
Lab window (p50):

| window | sensors | readings | p50 | p50 per sensor-day |
|---|---|---|---|---|
| 6 h | 153 | 81,873 | 242 ms | 6.3 ms |
| 24 h | 153 | 295,497 | 689 ms | 4.5 ms |

## 4. Improvements

### 4.1 The new features

At 24 h, compared with the part 1 features alone:

- PR-AUC goes from 0.923 to 0.951.
- Recall goes from 0.818 to 0.873 at the same false-alarm rate (0.009-0.010 per
  sensor-day).
- Each new feature, dropped in turn (the neighbour slope with its count):
  - **`lw_flat_run_share`** carries the stuck values: without it, stuck recall falls
    from 0.653 to 0.480 and PR-AUC to 0.933.
  - **`lw_neighbour_slope_delta`** carries drift: without it, drift recall falls from
    0.742 to 0.684, false alarms rise from 0.010 to 0.013 per sensor-day, and PR-AUC
    falls to 0.938.
  - **`lw_trend_scatter_ratio`** adds nothing measurable: PR-AUC 0.953 without it at
    24 h, 0.859 against 0.861 at 6 h.

### 4.2 The window length

24 h is the only length within budget, and it has the higher PR-AUC (0.951 against
0.861). Its cost is the delay: a fault shows at most 24 h plus the job interval after
it starts, against 6 h.

At 6 h, drift recall is 0.436 (against 0.742 at 24 h). In 6 h a slow drift moves the
level little more than the noise does.

### 4.3 A bug the first run found

The first run used `PreProcess.deduplicate` on each long window. That function's
packet-order checks are made for 20 s, so it dropped the start and the end of long
windows (2,010 warnings in a smoke run of 4 sources).

`LongPreProcess.unique_readings` replaced it: one reading per sensor and timestamp.
The tests `test_a_long_window_keeps_all_its_readings` and
`test_a_restarted_packet_order_keeps_its_readings` cover it.

## 5. Caveats

- **Injected drift is fast.** It builds within one window, while real drift (Intel
  Lab's batteries) takes about 2 weeks. A drift that slow moves a 24 h window far
  less than the drift injected here.
- **No evidence on real faults** (test 2). The model flags real-fault windows at the
  clean rate. Two possible reasons, neither tested:
  - Intel's faults are values out of range, which the static checks catch live.
  - A 24 h window is too short for a 2-week battery decline.

  The Intel-only model, by contrast, flags 0.266 of Intel Lab's real-fault windows
  and none of its clean ones. Intel Lab is the source that model trained on. Only
  Intel Lab and Bellinge have real-fault windows in the test part.
- **The neighbour slope assumes one faulty sensor per cluster at a time.** A fault
  that hits a whole cluster at once (a shared power supply, a shared calibration)
  moves every slope together and is not seen as drift.
- **Array of Things gives about 10 days** (24 h blocks every 1,801 h). It is also the
  weakest source, held out (PR-AUC 0.411) and unseen (0.344), and the furthest over
  budget.
- **The budget holds pooled, not per source** (test 1): `array_of_things` 0.108 and
  `uk_flood` 0.048 per sensor-day. As unseen sources, `bellinge` (0.074), `uk_flood`
  (0.056), `nab` (0.052) and `intel_lab` (0.047) are also over.
- **Live, slow sensors get only the static checks until the DB job lands.**
  `AnomalyDetector` now scores the fast sensors only. It logs the slow ones it leaves
  out, and nothing reads 24 h back from the database yet.
- **`AnomalyDetector.is_short` assumes 20 s windows** (`sample_count /
  window_seconds`). A live buffer that flushes by count rather than by time would
  route sensors on a wrong rate. Not confirmed with Dev.
- **Some cells are small:** `usgs`, `nab`, `noaa_tides` and `emergency_calls` have a
  few test windows of some kinds; see the seed counts in the tables.
- **The settings now hold one length** (24 h). A rerun of section 9 measures 24 h
  only; add 21600.0 back to `window_seconds` to compare again.

## 6. What next

1. **A batch job reading from the database.** Every job interval it reads the last
   24 h of each slow sensor, builds the rows with `process_long_window` and runs
   `LongAnomalyDetector.from_directory("models/long_window/24h")`.
2. **History features** over weeks (a sensor against its own past), for the 2-week
   drift a 24 h window cannot see.
3. **Verdicts to monitoring**, as the short model's go.
4. Drop or rework `lw_trend_scatter_ratio`, which adds nothing measurable.
5. Look at `array_of_things` and `uk_flood`, the sources over budget: a threshold per
   source, or what their clean windows share with the faults.
