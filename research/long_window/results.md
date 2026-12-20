# Long-window model: anomalies that build up over hours (#96, part 2)

> **Since #66** the saved long-window model cleans each sensor's 5-minute grid with
> its own tuned Kalman before the features, in training and live. Its numbers are
> in `research/cleaning/results.md` section 8; the tables below are from before the
> cleaning.
>
> **After #186** the 24 h model was retrained as-is on trustworthy labels, QARTOD
> screening, and 40-day streamed Array of Things blocks (section 4.5, compared
> against the shipped #128 Kalman + `fft` baseline). The target is met (`0.008`
> false alarms per sensor-day, all 19 sources under the `0.04` budget in test 1,
> `array_of_things` PR-AUC `0.454 -> 0.797`). The newly trained model is kept local
> and has **not** replaced `src/guardian_layer/ai/models_bin/` yet.

## 1. Question

#13 split anomaly detection into a short-window model (20 s, the live stream; part 1,
`research/short_window/results.md`) and a long-window model (hours, read from the
database). This is the long one: a model for the 19 slow sources (one reading every
24 s or slower), whose faults (a stuck value, a drift) build up over hours and do not
show in a 20 s window. It is compared with the model those sensors got before this
change (`research/general_model/baseline_training.ipynb`, Intel Lab only, on 20 s windows), with
the features of part 1 alone, and with the other model families of `research/general_model/general_model.ipynb`.

**Short answer.**

- **The target is met at 24 h, not at 6 h.** At 24 h the model raises 0.008 false
  alarms per sensor-day on clean held-out windows (budget 0.04, one per sensor per 25
  days) at a held-out PR-AUC of 0.951. The part 1 features alone reach 0.923, and the
  Intel-only model 0.125. At 6 h it raises 0.048 false alarms per sensor-day, over
  budget, at PR-AUC 0.861.
- **The settings keep 24 h** (`long_window.window_seconds: [86400.0]`). A fault is
  then seen at most 24 h plus the job interval after it starts.
- **The new features help with stuck values and drift.** Recall on stuck values goes
  from 0.463 to 0.643 and on drift from 0.640 to 0.734 against the part 1 features
  alone. The longest flat run carries the stuck recall, and the neighbour slope the
  drift recall and part of the false-alarm rate. The trend-vs-scatter ratio adds
  nothing measurable (PR-AUC 0.953 without it).
- **On real faults it finds almost nothing (Intel batteries, Bellinge flags).** It
  flags them barely more often than clean windows (Intel 0.035 vs 0.027, Bellinge
  0.025 vs 0.018). The recall above is on injected faults.
- **Two sources are over budget on their own.** Pooled, the false alarms are within
  budget; per source, `array_of_things` (0.099 per sensor-day) and `uk_flood`
  (0.048) are not. As an unseen source, `array_of_things` does worst (PR-AUC 0.372,
  0.222 false alarms per sensor-day).
- **The model those sensors got before cannot work on a 20 s window** (test 5). A
  slow sensor has 1.000-1.069 readings in a live 20 s window and never the 4 that
  section 4's features need.
- **XGBoost stays the best family.** On the long features, binary XGBoost scores a
  PR-AUC of 0.948, against 0.510 for logistic regression, 0.199 for Isolation Forest
  and 0.132 for LOF.
- **Latency:** 4.5 ms per sensor-day (p50), features and model included: 696 ms for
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
  | 6 h | 3,697,491 | 1,993,876 | 505,864 | 1,092,835 |
  | 24 h | 941,239 | 506,428 | 134,277 | 282,503 |

  The counts are the same for every seed; the rows dropped by the gaps make up the
  difference.
- **Model.** Section 4's `BaselineModel.fit` (XGBoost, classes `sensor_malfunction`
  and `not_sensor_data`) on the 21 `lw_` keys.
  - Threshold: the best validation F1 among the thresholds that keep clean windows
    within 0.04 false alarms per sensor-day.
  - The threshold is pooled over all sources. A per-rate threshold is added only
    where a reading rate misses the budget at the pooled one: at 24 h, none in any
    seed; at 6 h, 6 rates in each of seeds 0-2.
  - Pooled thresholds: 24 h 0.949, 0.942 and 0.947; 6 h 0.923, 0.925 and 0.923.
  - The seed-0 model is saved to `models/long_window/{6h,24h}/` with `metrics.json`.
- **Numbers** are mean ± sample sd over injection seeds 0-2.
  - A cell marked "(2 seeds)" or "(1 seed)" averages only the seeds that had test
    windows of that kind; n/a means no seed had any.
  - Run time: 3.5 h for 6 h windows and 2.7 h for 24 h, 19 sources and 3 seeds each
    (test 5, run once, not included).
- **The Intel-only model** is section 4's, retrained on the current code: the
  2026-10-11 local copy was a binary model that the current `BaselineModel` refuses
  to load. It scores section 4's columns of the same long windows (comparisons, tests
  2-3) and live 20 s windows (test 5).

## 3. Results

### 3.1 Target

| window | clean false alarms / sensor-day | PR-AUC | PR-AUC gain over reuse only | PR-AUC gain over Intel-only | met |
|---|---|---|---|---|---|
| 6 h | 0.048 | 0.861 | 0.046 | 0.756 | no |
| 24 h | 0.008 | 0.951 | 0.029 | 0.826 | yes |

The target, set before the runs, is at most 0.04 false alarms per sensor-day (one
per sensor per 25 days) on clean held-out windows, and a held-out PR-AUC above both
the reuse-only model and the Intel-only model.

### 3.2 Comparisons, all held-out windows, 24 h

- `reuse only`: part 1's features on the grid, without the four new keys.
- `without ...`: one new feature dropped.
- `Intel-only (section 4)`: the model the slow sensors got before.
- `family: ...`: section 3's families fitted on the same rows. Each uses its own
  threshold rule, not the budget.

| | precision | recall | PR-AUC | false alarms / sensor-day | stuck | drift | sine | ramp | pattern | uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| long-window | 0.919 ± 0.004 | 0.869 ± 0.002 | 0.951 ± 0.002 | 0.008 ± 0.001 | 0.643 ± 0.005 | 0.734 ± 0.009 | 0.974 ± 0.001 | 0.995 ± 0.001 | 0.946 ± 0.005 | 0.905 ± 0.010 |
| reuse only | 0.889 ± 0.032 | 0.827 ± 0.013 | 0.923 ± 0.001 | 0.011 ± 0.004 | 0.463 ± 0.023 | 0.640 ± 0.031 | 0.975 ± 0.005 | 0.993 ± 0.001 | 0.951 ± 0.008 | 0.910 ± 0.011 |
| without trend vs scatter | 0.920 ± 0.002 | 0.869 ± 0.002 | 0.953 ± 0.001 | 0.008 ± 0.000 | 0.652 ± 0.010 | 0.723 ± 0.000 | 0.974 ± 0.000 | 0.995 ± 0.001 | 0.946 ± 0.005 | 0.906 ± 0.006 |
| without flat run | 0.913 ± 0.015 | 0.839 ± 0.006 | 0.934 ± 0.002 | 0.009 ± 0.002 | 0.477 ± 0.006 | 0.712 ± 0.010 | 0.971 ± 0.007 | 0.995 ± 0.000 | 0.947 ± 0.007 | 0.902 ± 0.010 |
| without neighbour slope | 0.873 ± 0.011 | 0.873 ± 0.009 | 0.939 ± 0.002 | 0.014 ± 0.001 | 0.673 ± 0.023 | 0.700 ± 0.022 | 0.980 ± 0.005 | 0.995 ± 0.001 | 0.952 ± 0.008 | 0.921 ± 0.010 |
| Intel-only (section 4) | 0.120 ± 0.001 | 0.875 ± 0.001 | 0.125 ± 0.001 | 0.697 ± 0.001 | 0.685 ± 0.006 | 0.987 ± 0.002 | 0.839 ± 0.004 | 0.757 ± 0.004 | 0.969 ± 0.001 | 1.000 ± 0.000 |
| family: isolation_forest | 0.235 ± 0.021 | 0.255 ± 0.025 | 0.199 ± 0.007 | 0.091 ± 0.002 | 0.509 ± 0.026 | 0.037 ± 0.018 | 0.103 ± 0.011 | 0.341 ± 0.166 | 0.532 ± 0.054 | 0.037 ± 0.016 |
| family: lof | 0.166 ± 0.009 | 0.304 ± 0.019 | 0.132 ± 0.009 | 0.166 ± 0.004 | 0.384 ± 0.014 | 0.345 ± 0.034 | 0.169 ± 0.017 | 0.339 ± 0.077 | 0.537 ± 0.048 | 0.059 ± 0.012 |
| family: xgboost | 0.705 ± 0.005 | 0.946 ± 0.002 | 0.948 ± 0.001 | 0.043 ± 0.001 | 0.816 ± 0.004 | 0.906 ± 0.002 | 0.992 ± 0.002 | 0.998 ± 0.000 | 0.971 ± 0.002 | 0.981 ± 0.003 |
| family: logistic_regression | 0.258 ± 0.001 | 0.702 ± 0.002 | 0.510 ± 0.004 | 0.220 ± 0.001 | 0.484 ± 0.018 | 0.278 ± 0.004 | 0.747 ± 0.009 | 0.912 ± 0.002 | 0.919 ± 0.003 | 0.863 ± 0.001 |

### 3.3 Comparisons, all held-out windows, 6 h

| | precision | recall | PR-AUC | false alarms / sensor-day | stuck | drift | sine | ramp | pattern | uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| long-window | 0.865 ± 0.004 | 0.711 ± 0.006 | 0.861 ± 0.001 | 0.048 ± 0.002 | 0.575 ± 0.006 | 0.444 ± 0.012 | 0.831 ± 0.004 | 0.981 ± 0.001 | 0.891 ± 0.003 | 0.529 ± 0.019 |
| reuse only | 0.850 ± 0.002 | 0.644 ± 0.001 | 0.816 ± 0.000 | 0.049 ± 0.001 | 0.410 ± 0.006 | 0.322 ± 0.003 | 0.808 ± 0.008 | 0.976 ± 0.002 | 0.862 ± 0.003 | 0.461 ± 0.009 |
| without trend vs scatter | 0.869 ± 0.009 | 0.702 ± 0.006 | 0.859 ± 0.001 | 0.046 ± 0.004 | 0.575 ± 0.003 | 0.437 ± 0.013 | 0.823 ± 0.003 | 0.982 ± 0.002 | 0.879 ± 0.003 | 0.503 ± 0.026 |
| without flat run | 0.862 ± 0.007 | 0.690 ± 0.004 | 0.846 ± 0.000 | 0.048 ± 0.003 | 0.434 ± 0.010 | 0.443 ± 0.008 | 0.827 ± 0.004 | 0.983 ± 0.003 | 0.887 ± 0.002 | 0.541 ± 0.009 |
| without neighbour slope | 0.848 ± 0.006 | 0.669 ± 0.003 | 0.831 ± 0.001 | 0.052 ± 0.003 | 0.554 ± 0.003 | 0.333 ± 0.002 | 0.811 ± 0.006 | 0.976 ± 0.002 | 0.868 ± 0.002 | 0.463 ± 0.007 |
| Intel-only (section 4) | 0.109 ± 0.000 | 0.892 ± 0.001 | 0.105 ± 0.001 | 3.158 ± 0.000 | 0.575 ± 0.004 | 0.991 ± 0.001 | 0.918 ± 0.002 | 0.862 ± 0.002 | 0.976 ± 0.000 | 1.000 ± 0.000 |
| family: isolation_forest | 0.219 ± 0.020 | 0.239 ± 0.020 | 0.159 ± 0.005 | 0.369 ± 0.013 | 0.419 ± 0.025 | 0.077 ± 0.022 | 0.069 ± 0.008 | 0.542 ± 0.174 | 0.310 ± 0.116 | 0.039 ± 0.017 |
| family: lof | 0.167 ± 0.013 | 0.240 ± 0.013 | 0.128 ± 0.009 | 0.520 ± 0.029 | 0.391 ± 0.023 | 0.158 ± 0.021 | 0.160 ± 0.022 | 0.297 ± 0.059 | 0.413 ± 0.037 | 0.038 ± 0.003 |
| family: xgboost | 0.536 ± 0.005 | 0.884 ± 0.001 | 0.866 ± 0.000 | 0.331 ± 0.008 | 0.775 ± 0.004 | 0.686 ± 0.004 | 0.970 ± 0.001 | 0.999 ± 0.000 | 0.980 ± 0.000 | 0.885 ± 0.001 |
| family: logistic_regression | 0.192 ± 0.001 | 0.608 ± 0.001 | 0.439 ± 0.000 | 1.109 ± 0.004 | 0.435 ± 0.003 | 0.336 ± 0.004 | 0.787 ± 0.003 | 0.731 ± 0.001 | 0.913 ± 0.003 | 0.430 ± 0.003 |

### 3.4 Test 1, held-out windows per source, 24 h

| | precision | recall | PR-AUC | false alarms / sensor-day | stuck | drift | sine | ramp | pattern | uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| array_of_things | 0.327 ± 0.007 | 0.602 ± 0.022 | 0.445 ± 0.021 | 0.099 ± 0.003 | 0.698 ± 0.043 | 0.553 ± 0.051 | 0.759 ± 0.024 | 0.962 ± 0.029 | 0.467 ± 0.047 | 0.196 ± 0.034 |
| beijing | 0.938 ± 0.008 | 0.822 ± 0.009 | 0.942 ± 0.004 | 0.006 ± 0.001 | 0.416 ± 0.007 | 0.639 ± 0.021 | 0.986 ± 0.004 | 1.000 ± 0.001 | 0.978 ± 0.008 | 0.870 ± 0.011 |
| bellinge | 0.807 ± 0.011 | 0.696 ± 0.016 | 0.826 ± 0.018 | 0.018 ± 0.000 | 0.431 ± 0.082 | 0.526 ± 0.067 | 0.741 ± 0.026 | 0.930 ± 0.017 | 0.756 ± 0.031 | 0.758 ± 0.023 |
| chicago_beach | 0.921 ± 0.010 | 0.771 ± 0.019 | 0.903 ± 0.004 | 0.007 ± 0.001 | 0.359 ± 0.015 | 0.575 ± 0.016 | 0.957 ± 0.003 | 0.988 ± 0.006 | 0.984 ± 0.003 | 0.644 ± 0.046 |
| emergency_calls | 1.000 ± 0.000 | 0.772 ± 0.045 | 0.978 ± 0.020 | 0.000 ± 0.000 | 0.389 ± 0.347 | 0.667 ± 0.289 | 0.833 ± 0.289 | 1.000 ± 0.000 (2 seeds) | 0.722 ± 0.255 | 1.000 ± 0.000 |
| ett | 0.898 ± 0.027 | 0.849 ± 0.030 | 0.951 ± 0.009 | 0.011 ± 0.003 | 0.561 ± 0.110 | 0.587 ± 0.038 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.994 ± 0.011 |
| intel_lab | 0.701 ± 0.060 | 0.551 ± 0.053 | 0.723 ± 0.035 | 0.027 ± 0.004 | 0.519 ± 0.085 | 0.397 ± 0.129 | 0.611 ± 0.072 | 0.958 ± 0.072 | 0.220 ± 0.102 | 0.575 ± 0.065 |
| jena | 0.941 ± 0.003 | 0.860 ± 0.018 | 0.945 ± 0.004 | 0.006 ± 0.001 | 0.510 ± 0.085 | 0.581 ± 0.083 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.939 ± 0.055 | 1.000 ± 0.000 |
| melbourne | 0.967 ± 0.003 | 0.880 ± 0.003 | 0.969 ± 0.002 | 0.003 ± 0.000 | 0.497 ± 0.025 | 0.861 ± 0.011 | 0.986 ± 0.005 | 0.997 ± 0.001 | 0.936 ± 0.004 | 0.967 ± 0.015 |
| nab | 0.667 ± 0.577 | 0.300 ± 0.265 | 0.705 ± 0.115 | 0.000 ± 0.000 | 0.167 ± 0.289 | 0.500 ± 0.707 (2 seeds) | 0.333 ± 0.577 | 1.000 (1 seed) | 0.000 (1 seed) | 0.000 ± 0.000 |
| noaa_tides | 1.000 ± 0.000 | 0.779 ± 0.035 | 0.960 ± 0.046 | 0.000 ± 0.000 | 0.833 ± 0.289 | 0.000 ± 0.000 (2 seeds) | 1.000 ± 0.000 | 1.000 (1 seed) | 1.000 ± 0.000 | 0.489 ± 0.429 |
| sensor_community | 0.700 ± 0.110 | 0.512 ± 0.073 | 0.727 ± 0.072 | 0.025 ± 0.005 | 0.556 ± 0.192 | 0.398 ± 0.131 | 0.454 ± 0.135 | 0.970 ± 0.052 | 0.294 ± 0.042 | 0.485 ± 0.079 |
| traffic_speeds | 0.986 ± 0.012 | 0.874 ± 0.008 | 0.981 ± 0.006 | 0.001 ± 0.001 | 0.446 ± 0.064 | 0.912 ± 0.040 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.930 ± 0.032 | 0.945 ± 0.049 |
| uci_air_quality | 0.967 ± 0.001 | 0.668 ± 0.025 | 0.911 ± 0.013 | 0.003 ± 0.000 | 0.287 ± 0.101 | 0.122 ± 0.031 | 0.989 ± 0.019 | 1.000 ± 0.000 | 0.978 ± 0.038 | 0.716 ± 0.094 |
| uci_household | 0.988 ± 0.014 | 0.843 ± 0.044 | 0.963 ± 0.015 | 0.001 ± 0.001 | 0.305 ± 0.059 | 0.725 ± 0.042 | 0.991 ± 0.015 | 1.000 ± 0.000 | 0.987 ± 0.022 | 1.000 ± 0.000 |
| uci_load | 0.983 ± 0.001 | 0.936 ± 0.002 | 0.988 ± 0.001 | 0.002 ± 0.000 | 0.835 ± 0.006 | 0.802 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.977 ± 0.002 | 0.998 ± 0.001 |
| uk_flood | 0.673 ± 0.047 | 0.908 ± 0.018 | 0.909 ± 0.003 | 0.048 ± 0.009 | 0.606 ± 0.080 | 0.837 ± 0.024 | 0.996 ± 0.007 | 1.000 ± 0.000 | 0.974 ± 0.022 | 0.976 ± 0.010 |
| uk_traffic | 1.000 ± 0.000 | 0.874 ± 0.101 | 0.961 ± 0.045 | 0.000 ± 0.000 | 0.533 ± 0.503 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.889 ± 0.192 | 1.000 ± 0.000 |
| usgs | 0.667 ± 0.577 | 0.583 ± 0.520 | 0.833 ± 0.289 | 0.013 ± 0.023 | 0.000 ± 0.000 (2 seeds) | 1.000 (1 seed) | n/a | 1.000 ± 0.000 (2 seeds) | 1.000 (1 seed) | 0.000 (1 seed) |

### 3.5 Test 2, real faults, 24 h

`flagged` is the share of a source's windows with a real fault that are flagged.
`clean test windows flagged` is the same share over that source's clean test windows.

- Intel Lab: low battery voltage, or a value outside its physical range.
- Bellinge: the dataset's quality flags.

In tests 2 and 3, only windows with 6 filled buckets count, the ones
`LongAnomalyDetector` scores, as for the clean windows they are compared with.

| | windows | flagged | clean test windows flagged |
|---|---|---|---|
| bellinge / long-window | 3156.000 ± 0.000 | 0.025 ± 0.002 | 0.018 ± 0.000 |
| bellinge / Intel-only (section 4) | 3156.000 ± 0.000 | 0.436 ± 0.001 | 0.707 ± 0.001 |
| intel_lab / long-window | 1998.000 ± 0.000 | 0.035 ± 0.002 | 0.027 ± 0.004 |
| intel_lab / Intel-only (section 4) | 1998.000 ± 0.000 | 0.267 ± 0.000 | 0.000 ± 0.000 |

### 3.6 Test 3, events, 24 h

The windows of a real event: flood days in `emergency_calls` and NAB's labelled
events. Events are not sensor faults, so a low `flagged` is right here.

| | windows | flagged | clean test windows flagged |
|---|---|---|---|
| emergency_calls / long-window | 28.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| emergency_calls / Intel-only (section 4) | 28.000 ± 0.000 | 0.607 ± 0.000 | 0.569 ± 0.017 |
| nab / long-window | 26.000 ± 0.000 | 0.038 ± 0.038 | 0.000 ± 0.000 |
| nab / Intel-only (section 4) | 26.000 ± 0.000 | 0.885 ± 0.000 | 0.903 ± 0.051 |

### 3.7 Test 4, unseen source, 24 h

Each source is left out of training in turn and scored on its held-out windows at the
pooled threshold of the others. A new source has no reading rate of its own.

| | precision | recall | PR-AUC | false alarms / sensor-day | stuck | drift | sine | ramp | pattern | uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| array_of_things | 0.195 ± 0.012 | 0.675 ± 0.027 | 0.372 ± 0.047 | 0.222 ± 0.016 | 0.688 ± 0.052 | 0.717 ± 0.012 | 0.808 ± 0.050 | 0.939 ± 0.007 | 0.077 ± 0.044 | 0.844 ± 0.031 |
| beijing | 0.921 ± 0.031 | 0.709 ± 0.032 | 0.899 ± 0.001 | 0.007 ± 0.003 | 0.414 ± 0.074 | 0.386 ± 0.055 | 0.976 ± 0.013 | 0.999 ± 0.002 | 0.974 ± 0.006 | 0.468 ± 0.044 |
| bellinge | 0.464 ± 0.038 | 0.646 ± 0.012 | 0.613 ± 0.036 | 0.083 ± 0.009 | 0.373 ± 0.026 | 0.445 ± 0.032 | 0.705 ± 0.068 | 0.925 ± 0.008 | 0.761 ± 0.048 | 0.636 ± 0.051 |
| chicago_beach | 0.745 ± 0.059 | 0.820 ± 0.005 | 0.863 ± 0.009 | 0.030 ± 0.010 | 0.329 ± 0.041 | 0.626 ± 0.004 | 0.964 ± 0.019 | 0.992 ± 0.004 | 0.988 ± 0.003 | 0.871 ± 0.015 |
| emergency_calls | 1.000 ± 0.000 | 0.737 ± 0.166 | 0.974 ± 0.028 | 0.000 ± 0.000 | 0.389 ± 0.347 | 0.500 ± 0.500 | 0.667 ± 0.577 | 1.000 ± 0.000 (2 seeds) | 0.722 ± 0.255 | 1.000 ± 0.000 |
| ett | 0.769 ± 0.040 | 0.887 ± 0.023 | 0.939 ± 0.014 | 0.031 ± 0.007 | 0.565 ± 0.093 | 0.776 ± 0.027 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| intel_lab | 0.487 ± 0.028 | 0.395 ± 0.044 | 0.508 ± 0.038 | 0.048 ± 0.000 | 0.574 ± 0.116 | 0.204 ± 0.135 | 0.393 ± 0.190 | 0.784 ± 0.032 | 0.000 ± 0.000 | 0.392 ± 0.025 |
| jena | 0.907 ± 0.033 | 0.868 ± 0.024 | 0.933 ± 0.008 | 0.010 ± 0.004 | 0.558 ± 0.032 | 0.600 ± 0.088 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.939 ± 0.055 | 1.000 ± 0.000 |
| melbourne | 0.891 ± 0.009 | 0.831 ± 0.024 | 0.930 ± 0.004 | 0.011 ± 0.001 | 0.515 ± 0.049 | 0.671 ± 0.064 | 0.928 ± 0.010 | 0.984 ± 0.001 | 0.888 ± 0.014 | 0.973 ± 0.010 |
| nab | 0.644 ± 0.038 | 0.411 ± 0.084 | 0.617 ± 0.082 | 0.026 ± 0.011 | 0.333 ± 0.289 | 0.500 ± 0.707 (2 seeds) | 0.500 ± 0.500 | 1.000 (1 seed) | 0.000 (1 seed) | 0.000 ± 0.000 |
| noaa_tides | 1.000 ± 0.000 | 0.830 ± 0.087 | 0.984 ± 0.028 | 0.000 ± 0.000 | 0.917 ± 0.144 | 0.000 ± 0.000 (2 seeds) | 1.000 ± 0.000 | 1.000 (1 seed) | 1.000 ± 0.000 | 0.556 ± 0.509 |
| sensor_community | 0.700 ± 0.110 | 0.512 ± 0.073 | 0.727 ± 0.072 | 0.025 ± 0.005 | 0.556 ± 0.192 | 0.398 ± 0.131 | 0.454 ± 0.135 | 0.970 ± 0.052 | 0.294 ± 0.042 | 0.485 ± 0.079 |
| traffic_speeds | 0.777 ± 0.072 | 0.644 ± 0.040 | 0.839 ± 0.024 | 0.022 ± 0.010 | 0.351 ± 0.105 | 0.334 ± 0.154 | 0.990 ± 0.017 | 1.000 ± 0.000 | 0.416 ± 0.091 | 0.740 ± 0.142 |
| uci_air_quality | 0.992 ± 0.007 | 0.617 ± 0.030 | 0.895 ± 0.019 | 0.001 ± 0.001 | 0.160 ± 0.061 | 0.030 ± 0.052 | 0.978 ± 0.037 | 1.000 ± 0.000 | 0.978 ± 0.038 | 0.662 ± 0.129 |
| uci_household | 0.978 ± 0.015 | 0.805 ± 0.054 | 0.937 ± 0.021 | 0.002 ± 0.001 | 0.146 ± 0.029 | 0.638 ± 0.189 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.987 ± 0.022 | 1.000 ± 0.000 |
| uci_load | 0.891 ± 0.004 | 0.790 ± 0.018 | 0.930 ± 0.008 | 0.011 ± 0.000 | 0.580 ± 0.072 | 0.195 ± 0.063 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.977 ± 0.002 | 0.987 ± 0.013 |
| uk_flood | 0.643 ± 0.018 | 0.916 ± 0.009 | 0.909 ± 0.003 | 0.055 ± 0.003 | 0.635 ± 0.055 | 0.849 ± 0.018 | 0.996 ± 0.007 | 1.000 ± 0.000 | 0.978 ± 0.014 | 0.984 ± 0.017 |
| uk_traffic | 1.000 ± 0.000 | 0.860 ± 0.085 | 0.975 ± 0.023 | 0.000 ± 0.000 | 0.422 ± 0.367 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.889 ± 0.192 | 1.000 ± 0.000 |
| usgs | 0.833 ± 0.289 | 0.750 ± 0.250 | 0.864 ± 0.236 | 0.013 ± 0.023 | 0.500 ± 0.707 (2 seeds) | 1.000 (1 seed) | n/a | 1.000 ± 0.000 (2 seeds) | 1.000 (1 seed) | 0.000 (1 seed) |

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
| 6 h | 153 | 81,873 | 245 ms | 6.4 ms |
| 24 h | 153 | 295,497 | 696 ms | 4.5 ms |

## 4. Improvements

### 4.1 The new features

At 24 h, compared with the part 1 features alone:

- PR-AUC goes from 0.923 to 0.951.
- Recall goes from 0.827 to 0.869, at a lower false-alarm rate (0.008 against 0.011
  per sensor-day).
- Each of the four new keys, dropped in turn:
  - **`lw_flat_run_share`** carries the stuck values: without it, stuck recall falls
    from 0.643 to 0.477 and PR-AUC to 0.934.
  - **`lw_neighbour_slope_delta`** carries drift: without it, drift recall falls from
    0.734 to 0.700, false alarms rise from 0.008 to 0.014 per sensor-day, and PR-AUC
    falls to 0.939.
  - **`lw_trend_scatter_ratio`** adds nothing measurable: PR-AUC 0.953 without it at
    24 h, 0.859 against 0.861 at 6 h.

### 4.2 The window length

24 h is the only length within budget, and it has the higher PR-AUC (0.951 against
0.861). Its cost is the delay: a fault shows at most 24 h plus the job interval after
it starts, against 6 h.

At 6 h, drift recall is 0.444 (against 0.734 at 24 h). In 6 h a slow drift moves the
level little more than the noise does.

### 4.3 A bug the first run found

The first run used `PreProcess.deduplicate` on each long window. That function's
packet-order checks are made for 20 s, so it dropped the start and the end of long
windows (2,010 warnings in a smoke run of 4 sources).

`LongPreProcess.unique_readings` replaced it: one reading per sensor and timestamp.
The tests `test_a_long_window_keeps_all_its_readings` and
`test_a_restarted_packet_order_keeps_its_readings` cover it.

### 4.4 Re-check after cleaning (#128)

Section 4.1's features were picked on raw series. Since #66 each sensor's grid is
cleaned with a Kalman first, so the choices were run again on the cleaned 24 h tables
(validation rows, injection seeds 0-2, mean ± sd).

Rule, fixed before the run: the mean unseen-source PR-AUC rises by more than the
noise (the larger of either row's sd and 0.01), the pooled validation PR-AUC drops by
0.02 at most, and validation false alarms stay within the 0.04 per sensor-day budget.
Each mean is over the sources scorable in every seed and variant (a source whose
validation rows lack a class on some seed is left out).

- **Long-only features: all kept.** Today 0.849 ± 0.005; each drop is lower:
  - minus `lw_flat_run_share` 0.822: Intel Lab held out falls from 0.573 to 0.355 and
    stuck recall from 0.682 to 0.507;
  - minus `lw_neighbour_slope_delta` 0.841: drift recall falls from 0.757 to 0.676;
  - minus `lw_trend_scatter_ratio` 0.838.
- **Decoupling: fft beats haar on validation (a tie on test, below).** 0.861 ± 0.005 against 0.849 ± 0.005: a gain of
  0.012, above the 0.010 margin. Pooled PR-AUC 0.956 against 0.954; false alarms 0.007
  against 0.010 per sensor-day. none 0.850, db4 0.853, ssa 0.849.
  - Most of the gain is Intel Lab held out (0.731 ± 0.067 against 0.573 ± 0.016).
  - haar adds nothing over no decoupling here (0.849 against 0.850).
- **XGBoost settings: unchanged.** Scored on pooled validation PR-AUC (no unseen fits):
  the defaults (100 trees, depth 6, rate 0.3: 0.956) are the smallest setting within
  0.005 of the best (0.957).
- **Kalman: unchanged.** Seed 0 with the fft columns: ratio 0.9 scores 0.862, ratio 2.7
  0.863, the filter 0.859, ratio 0.3 0.849, no cleaning 0.830. 2.7 is higher by 0.001,
  well inside the 0.01 margin, so 0.9 stays (the printed `long pick:` is section 12's
  plain highest, without the margin).

Shipped (#128): the job reads `lw_fft_*` in place of `lw_haar_*`, and the model is
retrained on them. Its test windows, read once (haar before, fft after), still meet
the target:

| What it measures | Pass if | haar | fft |
|---|---|---|---|
| Healthy sensors wrongly flagged, per sensor per day | ≤ 0.04 | 0.013 | 0.011 |
| How much better it finds faults than the same model without its four long-window features (PR-AUC gain over reuse only) | > 0 | +0.028 | +0.029 |
| How much better it finds faults than the old Intel-only model (PR-AUC gain) | > 0 | +0.821 | +0.822 |

The source each model never saw (test 4, mean over the 19 sources) and the sources the
validation gain came from:

| Test windows | haar | fft |
|---|---|---|
| Unseen-source PR-AUC, mean | 0.822 | 0.823 |
| Intel Lab held out (unseen) | 0.398 | 0.405 |
| Intel Lab, its own test windows | 0.653 | 0.604 |
| `sensor_community`, its own test windows | 0.733 | 0.707 |
| `nab`, its own test windows | 0.602 | 0.576 |

On test the switch is a tie: the validation gain, mostly Intel Lab held out (+0.158,
sd 0.067), does not hold (+0.007). fft still ships, for one decoupling in both models
and slightly fewer false alarms. As in #66 (cleaning results 8), a long-window
validation gain carried by one source did not hold on test: a later long-window pick
should also hold with its largest contributing source left out.

Output, pasted verbatim:

```
## Re-check 4a: long-only features
| | unseen_array_of_things | unseen_beijing | unseen_bellinge | unseen_chicago_beach | unseen_emergency_calls | unseen_ett | unseen_intel_lab | unseen_jena | unseen_melbourne | unseen_noaa_tides | unseen_sensor_community | unseen_traffic_speeds | unseen_uci_air_quality | unseen_uci_household | unseen_uci_load | unseen_uk_flood | unseen_uk_traffic | val_false_alarms_per_sensor_day | val_pr_auc | val_recall_drift | val_recall_stuck | unseen_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| current | 0.462 ± 0.010 | 0.882 ± 0.002 | 0.595 ± 0.020 | 0.864 ± 0.013 | 1.000 ± 0.000 | 0.951 ± 0.004 | 0.573 ± 0.016 | 0.923 ± 0.016 | 0.905 ± 0.004 | 1.000 ± 0.000 | 0.821 ± 0.041 | 0.878 ± 0.028 | 0.893 ± 0.019 | 0.906 ± 0.054 | 0.915 ± 0.008 | 0.904 ± 0.008 | 0.963 ± 0.055 | 0.010 ± 0.002 | 0.954 ± 0.001 | 0.757 ± 0.012 | 0.682 ± 0.024 | 0.849 ± 0.005 |
| minus lw_flat_run_share | 0.467 ± 0.016 | 0.887 ± 0.002 | 0.609 ± 0.032 | 0.858 ± 0.011 | 0.985 ± 0.026 | 0.929 ± 0.017 | 0.355 ± 0.020 | 0.918 ± 0.012 | 0.873 ± 0.006 | 0.979 ± 0.036 | 0.765 ± 0.057 | 0.931 ± 0.018 | 0.873 ± 0.008 | 0.899 ± 0.049 | 0.858 ± 0.007 | 0.835 ± 0.012 | 0.945 ± 0.031 | 0.011 ± 0.002 | 0.934 ± 0.002 | 0.730 ± 0.021 | 0.507 ± 0.019 | 0.822 ± 0.003 |
| minus lw_neighbour_slope_delta | 0.464 ± 0.010 | 0.852 ± 0.007 | 0.593 ± 0.017 | 0.863 ± 0.006 | 1.000 ± 0.000 | 0.961 ± 0.003 | 0.527 ± 0.062 | 0.916 ± 0.032 | 0.897 ± 0.009 | 0.987 ± 0.022 | 0.780 ± 0.049 | 0.900 ± 0.023 | 0.905 ± 0.019 | 0.904 ± 0.052 | 0.926 ± 0.007 | 0.908 ± 0.005 | 0.916 ± 0.077 | 0.008 ± 0.002 | 0.949 ± 0.000 | 0.676 ± 0.024 | 0.649 ± 0.019 | 0.841 ± 0.005 |
| minus lw_trend_scatter_ratio | 0.446 ± 0.035 | 0.878 ± 0.002 | 0.596 ± 0.007 | 0.861 ± 0.005 | 1.000 ± 0.000 | 0.948 ± 0.006 | 0.542 ± 0.040 | 0.920 ± 0.007 | 0.901 ± 0.002 | 0.987 ± 0.022 | 0.785 ± 0.048 | 0.862 ± 0.016 | 0.883 ± 0.014 | 0.880 ± 0.059 | 0.916 ± 0.007 | 0.905 ± 0.010 | 0.941 ± 0.065 | 0.009 ± 0.002 | 0.954 ± 0.001 | 0.737 ± 0.010 | 0.676 ± 0.017 | 0.838 ± 0.008 |
pick: current

## Re-check 4b: long decoupling
| | unseen_array_of_things | unseen_beijing | unseen_bellinge | unseen_chicago_beach | unseen_emergency_calls | unseen_ett | unseen_intel_lab | unseen_jena | unseen_melbourne | unseen_noaa_tides | unseen_sensor_community | unseen_traffic_speeds | unseen_uci_air_quality | unseen_uci_household | unseen_uci_load | unseen_uk_flood | unseen_uk_traffic | val_false_alarms_per_sensor_day | val_pr_auc | val_recall_drift | val_recall_stuck | unseen_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haar | 0.462 ± 0.010 | 0.882 ± 0.002 | 0.595 ± 0.020 | 0.864 ± 0.013 | 1.000 ± 0.000 | 0.951 ± 0.004 | 0.573 ± 0.016 | 0.923 ± 0.016 | 0.905 ± 0.004 | 1.000 ± 0.000 | 0.821 ± 0.041 | 0.878 ± 0.028 | 0.893 ± 0.019 | 0.906 ± 0.054 | 0.915 ± 0.008 | 0.904 ± 0.008 | 0.963 ± 0.055 | 0.010 ± 0.002 | 0.954 ± 0.001 | 0.757 ± 0.012 | 0.682 ± 0.024 | 0.849 ± 0.005 |
| none | 0.452 ± 0.007 | 0.866 ± 0.011 | 0.649 ± 0.037 | 0.858 ± 0.008 | 1.000 ± 0.000 | 0.945 ± 0.008 | 0.634 ± 0.054 | 0.933 ± 0.019 | 0.903 ± 0.005 | 0.994 ± 0.010 | 0.776 ± 0.084 | 0.870 ± 0.030 | 0.889 ± 0.028 | 0.914 ± 0.048 | 0.923 ± 0.007 | 0.899 ± 0.009 | 0.951 ± 0.080 | 0.008 ± 0.002 | 0.953 ± 0.001 | 0.735 ± 0.011 | 0.633 ± 0.022 | 0.850 ± 0.008 |
| fft | 0.467 ± 0.005 | 0.875 ± 0.008 | 0.596 ± 0.067 | 0.866 ± 0.009 | 0.996 ± 0.006 | 0.952 ± 0.008 | 0.731 ± 0.067 | 0.938 ± 0.033 | 0.907 ± 0.004 | 1.000 ± 0.000 | 0.823 ± 0.062 | 0.875 ± 0.034 | 0.891 ± 0.023 | 0.928 ± 0.032 | 0.921 ± 0.009 | 0.902 ± 0.007 | 0.970 ± 0.051 | 0.007 ± 0.002 | 0.956 ± 0.001 | 0.741 ± 0.030 | 0.635 ± 0.032 | 0.861 ± 0.005 |
| db4 | 0.453 ± 0.014 | 0.879 ± 0.007 | 0.626 ± 0.009 | 0.863 ± 0.013 | 1.000 ± 0.000 | 0.954 ± 0.007 | 0.641 ± 0.026 | 0.926 ± 0.009 | 0.904 ± 0.005 | 0.987 ± 0.022 | 0.798 ± 0.081 | 0.894 ± 0.011 | 0.893 ± 0.023 | 0.915 ± 0.044 | 0.915 ± 0.012 | 0.908 ± 0.009 | 0.949 ± 0.060 | 0.009 ± 0.003 | 0.956 ± 0.001 | 0.740 ± 0.023 | 0.665 ± 0.036 | 0.853 ± 0.005 |
| ssa | 0.459 ± 0.009 | 0.879 ± 0.009 | 0.658 ± 0.025 | 0.858 ± 0.010 | 1.000 ± 0.000 | 0.944 ± 0.012 | 0.502 ± 0.111 | 0.929 ± 0.025 | 0.896 ± 0.003 | 1.000 ± 0.000 | 0.798 ± 0.042 | 0.909 ± 0.032 | 0.879 ± 0.043 | 0.923 ± 0.040 | 0.931 ± 0.010 | 0.899 ± 0.009 | 0.961 ± 0.045 | 0.011 ± 0.001 | 0.955 ± 0.001 | 0.742 ± 0.012 | 0.654 ± 0.021 | 0.849 ± 0.009 |
pick: fft

## Re-check 5: long-window XGBoost settings
| | val_pr_auc | val_false_alarms_per_sensor_day |
|---|---|---|
| 100 trees, depth 4, rate 0.1 | 0.933 ± 0.001 | 0.013 ± 0.001 |
| 100 trees, depth 4, rate 0.3 | 0.948 ± 0.002 | 0.013 ± 0.001 |
| 100 trees, depth 6, rate 0.1 | 0.946 ± 0.002 | 0.011 ± 0.001 |
| 100 trees, depth 6, rate 0.3 | 0.956 ± 0.001 | 0.007 ± 0.002 |
| 100 trees, depth 8, rate 0.1 | 0.953 ± 0.001 | 0.011 ± 0.001 |
| 100 trees, depth 8, rate 0.3 | 0.956 ± 0.001 | 0.007 ± 0.002 |
| 300 trees, depth 4, rate 0.1 | 0.949 ± 0.001 | 0.013 ± 0.000 |
| 300 trees, depth 4, rate 0.3 | 0.954 ± 0.000 | 0.011 ± 0.001 |
| 300 trees, depth 6, rate 0.1 | 0.956 ± 0.001 | 0.010 ± 0.001 |
| 300 trees, depth 6, rate 0.3 | 0.957 ± 0.001 | 0.009 ± 0.001 |
| 300 trees, depth 8, rate 0.1 | 0.957 ± 0.000 | 0.007 ± 0.002 |
| 300 trees, depth 8, rate 0.3 | 0.954 ± 0.001 | 0.007 ± 0.002 |
long pick: 100 trees, depth 6, rate 0.3 (today: XGBoost defaults)

## Re-check 6: long-window Kalman, seed 0
| | unseen_array_of_things | unseen_beijing | unseen_bellinge | unseen_chicago_beach | unseen_emergency_calls | unseen_ett | unseen_intel_lab | unseen_jena | unseen_melbourne | unseen_nab | unseen_noaa_tides | unseen_sensor_community | unseen_traffic_speeds | unseen_uci_air_quality | unseen_uci_household | unseen_uci_load | unseen_uk_flood | unseen_uk_traffic | unseen_usgs | val_false_alarms_per_sensor_day | val_pr_auc | val_recall_drift | val_recall_stuck | unseen_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no cleaning | 0.442 ± 0.000 | 0.899 ± 0.000 | 0.477 ± 0.000 | 0.871 ± 0.000 | 1.000 ± 0.000 | 0.951 ± 0.000 | 0.826 ± 0.000 | 0.959 ± 0.000 | 0.920 ± 0.000 | 0.516 ± 0.000 | 0.982 ± 0.000 | 0.870 ± 0.000 | 0.885 ± 0.000 | 0.884 ± 0.000 | 0.955 ± 0.000 | 0.926 ± 0.000 | 0.900 ± 0.000 | 1.000 ± 0.000 | 0.500 ± 0.000 | 0.008 ± 0.000 | 0.958 ± 0.000 | 0.750 ± 0.000 | 0.661 ± 0.000 | 0.830 ± 0.000 |
| smoother, fixed ratio 0.9, jumps 4 | 0.471 ± 0.000 | 0.881 ± 0.000 | 0.522 ± 0.000 | 0.868 ± 0.000 | 0.989 ± 0.000 | 0.956 ± 0.000 | 0.765 ± 0.000 | 0.967 ± 0.000 | 0.905 ± 0.000 | 0.646 ± 0.000 | 1.000 ± 0.000 | 0.885 ± 0.000 | 0.856 ± 0.000 | 0.878 ± 0.000 | 0.959 ± 0.000 | 0.928 ± 0.000 | 0.899 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.008 ± 0.000 | 0.955 ± 0.000 | 0.745 ± 0.000 | 0.654 ± 0.000 | 0.862 ± 0.000 |
| smoother, fixed ratio 0.3, jumps 4 | 0.392 ± 0.000 | 0.867 ± 0.000 | 0.626 ± 0.000 | 0.852 ± 0.000 | 1.000 ± 0.000 | 0.959 ± 0.000 | 0.482 ± 0.000 | 0.965 ± 0.000 | 0.914 ± 0.000 | 0.744 ± 0.000 | 1.000 ± 0.000 | 0.838 ± 0.000 | 0.847 ± 0.000 | 0.874 ± 0.000 | 0.958 ± 0.000 | 0.906 ± 0.000 | 0.909 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.011 ± 0.000 | 0.952 ± 0.000 | 0.748 ± 0.000 | 0.672 ± 0.000 | 0.849 ± 0.000 |
| smoother, fixed ratio 2.7, jumps 4 | 0.455 ± 0.000 | 0.892 ± 0.000 | 0.611 ± 0.000 | 0.871 ± 0.000 | 1.000 ± 0.000 | 0.954 ± 0.000 | 0.761 ± 0.000 | 0.953 ± 0.000 | 0.918 ± 0.000 | 0.614 ± 0.000 | 1.000 ± 0.000 | 0.856 ± 0.000 | 0.856 ± 0.000 | 0.889 ± 0.000 | 0.948 ± 0.000 | 0.920 ± 0.000 | 0.898 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.008 ± 0.000 | 0.958 ± 0.000 | 0.762 ± 0.000 | 0.654 ± 0.000 | 0.863 ± 0.000 |
| filter, fixed ratio 0.9, jumps 4 | 0.439 ± 0.000 | 0.891 ± 0.000 | 0.576 ± 0.000 | 0.861 ± 0.000 | 1.000 ± 0.000 | 0.954 ± 0.000 | 0.857 ± 0.000 | 0.948 ± 0.000 | 0.916 ± 0.000 | 0.528 ± 0.000 | 1.000 ± 0.000 | 0.849 ± 0.000 | 0.841 ± 0.000 | 0.891 ± 0.000 | 0.959 ± 0.000 | 0.914 ± 0.000 | 0.903 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.010 ± 0.000 | 0.957 ± 0.000 | 0.754 ± 0.000 | 0.660 ± 0.000 | 0.859 ± 0.000 |
long pick: smoother, fixed ratio 2.7, jumps 4 (today: smoother, fixed ratio 0.9, jumps 4)
```

### 4.5 After #186 (trustworthy labels, QARTOD screening, 40-day AoT blocks)

Retrained as-is across injection seeds 0-2 (`long_main()`, all 19 `long_sources`,
24 h windows, unchanged features, Kalman smoother, and XGBoost defaults) after
#186's data, label, and block-streaming changes:

- **Setup delta vs #128:** per-sensor spread sizing, multi-day faults (`stuck`
  6 h-3 d, `drift` 12 h-3 d), visibility filtering (0 % invisible injected
  labels), QARTOD `CleanScreen` on unlabelled sources, 4-day UTC blocks for Array
  of Things (`block_hours: 96`, `sample_every_hours: 1800`, ~40 days / 45,902
  windows streamed block-by-block with `skipped_types` device stats removed),
  5-minute grid scaling (`step_seconds: 300.0`) on 24 h `sine`/`pattern`,
  budget-only `rate_thresholds` (0 rates over budget on seeds 0-1, 1 on seed 2),
  and clamping `PreProcess.shape_features` `rolling_variance_ratio` to
  `ratio_cap` (`1e6`, preventing a `3.588e+38 > float32.max` XGBoost crash on
  seed 1; `long_cache_version: 4`).
- **Artifacts:** saved locally to `~/.cache/guardian_layer/models_186/long_window/24h`
  (not committed; `src/guardian_layer/ai/models_bin/` is unchanged).
- **Comparison baseline:** shipped #128 (Kalman + `fft`,
  `src/guardian_layer/ai/models_bin/long_window-20261107T175846Z-1-001/long_window/24h/metrics.json`),
  not section 3's pre-Kalman #96 `haar` tables.

**Target verdict (`met=True`):**

| What it measures | Pass if | #128 (shipped) | #186 (as-is) |
|---|---|---|---|
| Healthy sensors wrongly flagged, per sensor per day | ≤ 0.04 | 0.011 | **0.008** |
| PR-AUC gain over reuse-only features | > 0 | +0.029 | **+0.043** |
| PR-AUC gain over old Intel-only model | > 0 | +0.822 | +0.817 |

**Key #128 vs #186 shifts (mean ± sd over seeds 0-2):**

| Metric | #128 (shipped) | #186 (as-is) |
|---|---|---|
| Pooled held-out PR-AUC / FA per sensor-day | 0.947 ± 0.001 / 0.011 ± 0.003 | 0.935 ± 0.001 / **0.008 ± 0.001** |
| Pooled `recall_stuck` / `recall_drift` | 0.633 ± 0.027 / 0.739 ± 0.019 | **0.680 ± 0.015** / 0.513 ± 0.017 |
| Reuse-only PR-AUC (`long-window` gain) | 0.918 ± 0.001 (+0.029) | 0.892 ± 0.001 (**+0.043**) |
| `array_of_things` Test 1 PR-AUC / FA per sensor-day | 0.454 / 0.145 | **0.797** / **0.030** |
| `array_of_things` Test 4 (unseen) PR-AUC / FA per sensor-day | 0.420 / 0.257 | **0.756** / **0.097** |
| `intel_lab` Test 1 PR-AUC / FA per sensor-day | 0.604 / 0.059 | **0.768** / **0.038** |
| `intel_lab` Test 4 (unseen) PR-AUC / FA per sensor-day | 0.405 / 0.056 | **0.705** / **0.050** |
| `uk_flood` Test 1 PR-AUC / FA per sensor-day | 0.906 / 0.039 | 0.814 / **0.035** |
| `uk_flood` Test 4 (unseen) PR-AUC / FA per sensor-day | 0.906 / 0.047 | 0.661 / 0.235 |
| `sensor_community` Test 1 / Test 4 PR-AUC | 0.707 / 0.707 | **0.865** / **0.845** |
| `nab` Test 1 / Test 4 PR-AUC | 0.576 / 0.517 | **0.671** / **0.698** |
| Mean unseen-source PR-AUC (19 sources) | 0.823 | 0.817 |
| Real faults flagged (`bellinge` / `intel_lab`) | 0.045 / 0.061 | 0.043 / 0.063 |
| Latency, 153 Intel Lab sensors (p50 / per sensor-day) | 815.9 ms / 5.33 ms | 792.6 ms / 5.18 ms |

**Key findings & follow-up recommendation (`uci_load` weighting):**

- **Every source is now under budget in Test 1:** `array_of_things` dropped from
  0.145 to 0.030 false alarms/sensor-day while jumping +0.343 in held-out PR-AUC
  (`0.454 -> 0.797`) and +0.336 unseen (`0.420 -> 0.756`). `intel_lab` also fell
  under budget (`0.059 -> 0.038`) and jumped +0.300 unseen (`0.405 -> 0.705`).
- **Honest multi-day drift is harder, and long-only features matter more:**
  pooled `recall_stuck` rose (`0.633 -> 0.680`) while `recall_drift` fell
  (`0.739 -> 0.513`) because 12 h-3 d drifts now start mid-window rather than
  always ramping across a full 24 h window. The PR-AUC advantage of the
  long-only features over reuse-only widened from `+0.029` to `+0.043`.
- **`uci_load` row capping is still worth testing before shipping:** in seed 0's
  942,616-row table, `uci_load` accounts for 431,214 rows (**45.75 %**), followed
  by `beijing` (20.19 %), `melbourne` (11.98 %), `chicago_beach` (7.28 %),
  `array_of_things` (4.87 %), `bellinge` (3.95 %), and `uk_flood` (1.57 %).
  `uci_load` still drives pooled `recall_drift` (`0.713` vs `0.22-0.42` on most
  other sources), and unseen `uk_flood` (`PR-AUC 0.661`, `0.235` FA/day) and
  `bellinge` (`0.568`, `0.103` FA/day) remain the main generalization weak spots.
  Run a `uci_load` row-capping / source-weighting ablation before replacing
  `src/guardian_layer/ai/models_bin/`.

Output of `long_main()`, pasted verbatim (local cache path abbreviated):

```
# 24h: model ~/.cache/guardian_layer/models_186/long_window/24h
settings: {"window_seconds": 86400.0, "grid_seconds": 300.0, "min_grid_points": 6, "injection_seeds": [0, 1, 2], "sources": ["array_of_things", "beijing", "bellinge", "chicago_beach", "emergency_calls", "ett", "intel_lab", "jena", "melbourne", "nab", "noaa_tides", "sensor_community", "traffic_speeds", "uci_air_quality", "uci_household", "uci_load", "uk_flood", "uk_traffic", "usgs"], "kinds": ["stuck", "drift", "sine", "ramp", "pattern", "uniform"], "budget_per_sensor_day": 0.04, "detection_delay_hours_at_most": "24 + the job interval", "seconds": 2364}
latency: {"sensors": 153.0, "readings": 295497.0, "p50_ms": 792.5766499993188, "p50_ms_per_sensor_day": 5.180239542479208}
target (<= 0.04 per sensor-day, PR-AUC above): met=True
{
  "clean false alarms per sensor-day": 0.00847516252725803,
  "PR-AUC minus reuse only": 0.04340177393091971,
  "PR-AUC minus Intel-only": 0.8170668517485371
}

## Test 5, Intel-only on live 20 s windows

| | windows | readings_per_window | share_with_4_or_more | false_alarms |
|---|---|---|---|---|
| array_of_things | 21294.000 ± 0.000 | 1.007 ± 0.000 | 0.000 ± 0.000 | 0.005 ± 0.000 |
| beijing | 3167.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| bellinge | 11148.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| chicago_beach | 375.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| emergency_calls | 20160.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| ett | 1152.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| intel_lab | 129747.000 ± 0.000 | 1.069 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| jena | 1152.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| melbourne | 8331.000 ± 0.000 | 1.012 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.000 |
| nab | 1072.000 ± 0.000 | 1.004 ± 0.000 | 0.000 ± 0.000 | 0.001 ± 0.000 |
| noaa_tides | 2400.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| sensor_community | 175376.000 ± 0.000 | 1.024 ± 0.000 | 0.000 ± 0.000 | 0.005 ± 0.000 |
| traffic_speeds | 3765.000 ± 0.000 | 1.039 ± 0.000 | 0.000 ± 0.000 | 0.008 ± 0.000 |
| uci_air_quality | 262.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| uci_household | 8634.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| uci_load | 33696.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| uk_flood | 406113.000 ± 0.000 | 1.005 ± 0.000 | 0.000 ± 0.000 | 0.003 ± 0.000 |
| uk_traffic | 1920.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| usgs | 864.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Comparisons, all held-out windows

| | precision | recall | f1 | false_alarms | pr_auc | false_alarms_per_sensor_day | recall_stuck | recall_drift | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-window | 0.917 ± 0.006 | 0.839 ± 0.007 | 0.876 ± 0.001 | 0.008 ± 0.001 | 0.935 ± 0.001 | 0.008 ± 0.001 | 0.680 ± 0.015 | 0.513 ± 0.017 | 0.981 ± 0.005 | 0.990 ± 0.001 | 0.978 ± 0.001 | 0.890 ± 0.005 |
| reuse only | 0.904 ± 0.005 | 0.774 ± 0.006 | 0.834 ± 0.001 | 0.009 ± 0.001 | 0.892 ± 0.001 | 0.009 ± 0.001 | 0.410 ± 0.018 | 0.408 ± 0.014 | 0.982 ± 0.003 | 0.986 ± 0.002 | 0.971 ± 0.001 | 0.886 ± 0.002 |
| without trend vs scatter | 0.921 ± 0.004 | 0.832 ± 0.006 | 0.874 ± 0.002 | 0.008 ± 0.000 | 0.934 ± 0.002 | 0.008 ± 0.000 | 0.671 ± 0.013 | 0.490 ± 0.019 | 0.981 ± 0.004 | 0.988 ± 0.001 | 0.978 ± 0.001 | 0.885 ± 0.006 |
| without flat run | 0.913 ± 0.009 | 0.803 ± 0.006 | 0.855 ± 0.001 | 0.009 ± 0.001 | 0.918 ± 0.001 | 0.009 ± 0.001 | 0.482 ± 0.020 | 0.504 ± 0.015 | 0.981 ± 0.003 | 0.989 ± 0.002 | 0.976 ± 0.001 | 0.888 ± 0.002 |
| without neighbour slope | 0.919 ± 0.010 | 0.807 ± 0.008 | 0.859 ± 0.001 | 0.008 ± 0.001 | 0.915 ± 0.001 | 0.008 ± 0.001 | 0.604 ± 0.014 | 0.422 ± 0.019 | 0.981 ± 0.002 | 0.985 ± 0.002 | 0.971 ± 0.002 | 0.879 ± 0.011 |
| Intel-only (section 4) | 0.116 ± 0.000 | 0.818 ± 0.002 | 0.204 ± 0.000 | 0.695 ± 0.000 | 0.118 ± 0.000 | 0.695 ± 0.000 | 0.618 ± 0.007 | 0.740 ± 0.001 | 0.840 ± 0.006 | 0.768 ± 0.011 | 0.944 ± 0.001 | 0.999 ± 0.001 |
| family: isolation_forest | 0.289 ± 0.015 | 0.307 ± 0.016 | 0.298 ± 0.015 | 0.085 ± 0.002 | 0.275 ± 0.009 | 0.085 ± 0.002 | 0.512 ± 0.016 | 0.071 ± 0.010 | 0.249 ± 0.090 | 0.060 ± 0.011 | 0.945 ± 0.020 | 0.004 ± 0.001 |
| family: lof | 0.185 ± 0.008 | 0.312 ± 0.015 | 0.232 ± 0.010 | 0.155 ± 0.006 | 0.165 ± 0.008 | 0.155 ± 0.006 | 0.468 ± 0.028 | 0.298 ± 0.022 | 0.142 ± 0.019 | 0.405 ± 0.024 | 0.462 ± 0.066 | 0.099 ± 0.014 |
| family: xgboost | 0.714 ± 0.004 | 0.913 ± 0.001 | 0.801 ± 0.002 | 0.041 ± 0.001 | 0.933 ± 0.002 | 0.041 ± 0.001 | 0.840 ± 0.004 | 0.699 ± 0.003 | 0.990 ± 0.002 | 0.998 ± 0.001 | 0.989 ± 0.002 | 0.961 ± 0.002 |
| family: logistic_regression | 0.427 ± 0.002 | 0.750 ± 0.001 | 0.544 ± 0.002 | 0.113 ± 0.001 | 0.601 ± 0.002 | 0.113 ± 0.001 | 0.615 ± 0.005 | 0.366 ± 0.007 | 0.918 ± 0.002 | 0.885 ± 0.006 | 0.978 ± 0.002 | 0.740 ± 0.014 |

## Test 1, held-out windows per source

| | precision | recall | f1 | false_alarms | pr_auc | false_alarms_per_sensor_day | recall_stuck | recall_drift | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| array_of_things | 0.708 ± 0.015 | 0.689 ± 0.036 | 0.699 ± 0.022 | 0.030 ± 0.002 | 0.797 ± 0.003 | 0.030 ± 0.002 | 0.603 ± 0.039 | 0.238 ± 0.064 | 0.925 ± 0.017 | 0.954 ± 0.010 | 0.932 ± 0.025 | 0.488 ± 0.132 |
| beijing | 0.909 ± 0.006 | 0.813 ± 0.004 | 0.858 ± 0.000 | 0.009 ± 0.001 | 0.923 ± 0.001 | 0.009 ± 0.001 | 0.601 ± 0.006 | 0.424 ± 0.014 | 0.980 ± 0.004 | 0.996 ± 0.002 | 0.995 ± 0.002 | 0.884 ± 0.013 |
| bellinge | 0.776 ± 0.035 | 0.627 ± 0.018 | 0.693 ± 0.011 | 0.021 ± 0.005 | 0.751 ± 0.006 | 0.021 ± 0.005 | 0.414 ± 0.025 | 0.224 ± 0.033 | 0.819 ± 0.027 | 0.920 ± 0.018 | 0.774 ± 0.009 | 0.628 ± 0.008 |
| chicago_beach | 0.846 ± 0.034 | 0.713 ± 0.024 | 0.774 ± 0.007 | 0.015 ± 0.004 | 0.841 ± 0.007 | 0.015 ± 0.004 | 0.505 ± 0.062 | 0.238 ± 0.028 | 0.966 ± 0.014 | 0.970 ± 0.009 | 0.977 ± 0.012 | 0.627 ± 0.038 |
| emergency_calls | 1.000 ± 0.000 | 0.606 ± 0.139 | 0.748 ± 0.112 | 0.000 ± 0.000 | 0.984 ± 0.022 | 0.000 ± 0.000 | 0.500 ± 0.500 | 0.167 ± 0.289 | 1.000 ± 0.000 | 0.667 ± 0.577 | 1.000 ± 0.000 | 0.333 ± 0.577 |
| ett | 0.856 ± 0.015 | 0.750 ± 0.035 | 0.799 ± 0.016 | 0.014 ± 0.002 | 0.851 ± 0.015 | 0.014 ± 0.002 | 0.279 ± 0.047 | 0.243 ± 0.156 | 1.000 ± 0.000 | 0.984 ± 0.013 | 1.000 ± 0.000 | 0.984 ± 0.027 |
| intel_lab | 0.675 ± 0.045 | 0.684 ± 0.074 | 0.676 ± 0.023 | 0.038 ± 0.012 | 0.768 ± 0.016 | 0.038 ± 0.012 | 0.500 ± 0.225 | 0.343 ± 0.247 | 0.960 ± 0.035 | 0.960 ± 0.035 | 0.812 ± 0.062 | 0.518 ± 0.076 |
| jena | 0.933 ± 0.010 | 0.854 ± 0.020 | 0.892 ± 0.016 | 0.007 ± 0.001 | 0.936 ± 0.004 | 0.007 ± 0.001 | 0.862 ± 0.060 | 0.322 ± 0.087 | 1.000 ± 0.000 | 0.977 ± 0.020 | 1.000 ± 0.000 | 0.966 ± 0.034 |
| melbourne | 0.925 ± 0.005 | 0.795 ± 0.017 | 0.855 ± 0.008 | 0.007 ± 0.001 | 0.925 ± 0.001 | 0.007 ± 0.001 | 0.630 ± 0.065 | 0.349 ± 0.033 | 0.985 ± 0.004 | 0.999 ± 0.001 | 0.964 ± 0.001 | 0.842 ± 0.005 |
| nab | 0.933 ± 0.115 | 0.389 ± 0.255 | 0.504 ± 0.221 | 0.007 ± 0.011 | 0.671 ± 0.160 | 0.007 ± 0.011 | 0.333 ± 0.577 | 0.000 ± 0.000 | 0.333 ± 0.577 | 1.000 ± 0.000 | 0.667 ± 0.577 | 0.000 ± 0.000 |
| noaa_tides | 1.000 ± 0.000 | 0.733 ± 0.058 | 0.845 ± 0.038 | 0.000 ± 0.000 | 0.921 ± 0.041 | 0.000 ± 0.000 | 0.333 ± 0.289 | 0.167 ± 0.289 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| sensor_community | 0.845 ± 0.032 | 0.754 ± 0.030 | 0.796 ± 0.007 | 0.015 ± 0.004 | 0.865 ± 0.023 | 0.015 ± 0.004 | 0.651 ± 0.215 | 0.262 ± 0.086 | 0.897 ± 0.090 | 0.897 ± 0.090 | 1.000 ± 0.000 | 0.833 ± 0.289 |
| traffic_speeds | 0.981 ± 0.007 | 0.767 ± 0.024 | 0.861 ± 0.017 | 0.002 ± 0.001 | 0.936 ± 0.002 | 0.002 ± 0.001 | 0.342 ± 0.125 | 0.315 ± 0.125 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.947 ± 0.027 | 0.991 ± 0.016 |
| uci_air_quality | 0.966 ± 0.023 | 0.700 ± 0.019 | 0.811 ± 0.020 | 0.003 ± 0.002 | 0.890 ± 0.022 | 0.003 ± 0.002 | 0.428 ± 0.086 | 0.083 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.683 ± 0.029 |
| uci_household | 0.994 ± 0.006 | 0.792 ± 0.019 | 0.881 ± 0.011 | 0.001 ± 0.001 | 0.945 ± 0.010 | 0.001 ± 0.001 | 0.481 ± 0.048 | 0.318 ± 0.048 | 0.992 ± 0.013 | 1.000 ± 0.000 | 0.984 ± 0.013 | 0.977 ± 0.023 |
| uci_load | 0.966 ± 0.003 | 0.917 ± 0.005 | 0.941 ± 0.002 | 0.004 ± 0.000 | 0.978 ± 0.001 | 0.004 ± 0.000 | 0.805 ± 0.015 | 0.713 ± 0.014 | 0.999 ± 0.001 | 0.997 ± 0.001 | 0.995 ± 0.001 | 0.995 ± 0.002 |
| uk_flood | 0.709 ± 0.026 | 0.763 ± 0.021 | 0.735 ± 0.016 | 0.035 ± 0.004 | 0.814 ± 0.014 | 0.035 ± 0.004 | 0.508 ± 0.067 | 0.220 ± 0.056 | 0.959 ± 0.039 | 0.976 ± 0.000 | 0.976 ± 0.012 | 0.939 ± 0.012 |
| uk_traffic | 1.000 ± 0.000 | 0.750 ± 0.050 | 0.857 ± 0.033 | 0.000 ± 0.000 | 0.928 ± 0.011 | 0.000 ± 0.000 | 0.556 ± 0.096 | 0.306 ± 0.048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.667 ± 0.333 |
| usgs | 1.000 ± 0.000 | 0.889 ± 0.192 | 0.933 ± 0.115 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | nan ± nan | nan ± nan | 1.000 ± 0.000 | nan ± nan | nan ± nan | nan ± nan |

## Test 2, real faults

| | windows | flagged | clean_test_flagged |
|---|---|---|---|
| bellinge / long-window | 3156.000 ± 0.000 | 0.043 ± 0.008 | 0.021 ± 0.005 |
| bellinge / Intel-only (section 4) | 3156.000 ± 0.000 | 0.432 ± 0.002 | 0.704 ± 0.002 |
| intel_lab / long-window | 1998.000 ± 0.000 | 0.063 ± 0.006 | 0.038 ± 0.012 |
| intel_lab / Intel-only (section 4) | 1998.000 ± 0.000 | 0.267 ± 0.000 | 0.000 ± 0.001 |

## Test 3, events

| | windows | flagged | clean_test_flagged |
|---|---|---|---|
| emergency_calls / long-window | 28.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| emergency_calls / Intel-only (section 4) | 28.000 ± 0.000 | 0.607 ± 0.000 | 0.586 ± 0.015 |
| nab / long-window | 26.000 ± 0.000 | 0.038 ± 0.000 | 0.007 ± 0.011 |
| nab / Intel-only (section 4) | 26.000 ± 0.000 | 0.885 ± 0.000 | 0.882 ± 0.020 |

## Test 4, unseen source

| | precision | recall | f1 | false_alarms | pr_auc | false_alarms_per_sensor_day | recall_stuck | recall_drift | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| array_of_things | 0.461 ± 0.055 | 0.764 ± 0.020 | 0.573 ± 0.040 | 0.097 ± 0.024 | 0.756 ± 0.010 | 0.097 ± 0.024 | 0.620 ± 0.024 | 0.333 ± 0.045 | 0.925 ± 0.025 | 0.917 ± 0.040 | 0.928 ± 0.030 | 0.869 ± 0.028 |
| beijing | 0.816 ± 0.029 | 0.728 ± 0.004 | 0.769 ± 0.015 | 0.018 ± 0.003 | 0.851 ± 0.008 | 0.018 ± 0.003 | 0.534 ± 0.060 | 0.248 ± 0.011 | 0.989 ± 0.002 | 0.996 ± 0.001 | 0.994 ± 0.002 | 0.604 ± 0.069 |
| bellinge | 0.395 ± 0.018 | 0.591 ± 0.006 | 0.473 ± 0.013 | 0.103 ± 0.008 | 0.568 ± 0.009 | 0.103 ± 0.008 | 0.398 ± 0.024 | 0.203 ± 0.017 | 0.823 ± 0.021 | 0.901 ± 0.022 | 0.765 ± 0.022 | 0.470 ± 0.060 |
| chicago_beach | 0.642 ± 0.027 | 0.730 ± 0.008 | 0.683 ± 0.016 | 0.046 ± 0.005 | 0.771 ± 0.013 | 0.046 ± 0.005 | 0.377 ± 0.006 | 0.257 ± 0.028 | 0.969 ± 0.003 | 0.976 ± 0.009 | 0.982 ± 0.009 | 0.820 ± 0.020 |
| emergency_calls | 1.000 ± 0.000 | 0.485 ± 0.052 | 0.652 ± 0.047 | 0.000 ± 0.000 | 0.963 ± 0.033 | 0.000 ± 0.000 | 0.667 ± 0.289 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.833 ± 0.289 | 0.500 ± 0.500 |
| ett | 0.687 ± 0.020 | 0.742 ± 0.030 | 0.713 ± 0.009 | 0.038 ± 0.005 | 0.787 ± 0.016 | 0.038 ± 0.005 | 0.178 ± 0.036 | 0.290 ± 0.140 | 1.000 ± 0.000 | 0.992 ± 0.013 | 1.000 ± 0.000 | 0.984 ± 0.013 |
| intel_lab | 0.601 ± 0.015 | 0.667 ± 0.058 | 0.631 ± 0.035 | 0.050 ± 0.001 | 0.705 ± 0.016 | 0.050 ± 0.001 | 0.500 ± 0.108 | 0.385 ± 0.225 | 0.940 ± 0.059 | 0.880 ± 0.059 | 0.750 ± 0.000 | 0.538 ± 0.087 |
| jena | 0.837 ± 0.020 | 0.843 ± 0.003 | 0.840 ± 0.011 | 0.018 ± 0.003 | 0.909 ± 0.003 | 0.018 ± 0.003 | 0.862 ± 0.069 | 0.253 ± 0.040 | 1.000 ± 0.000 | 0.977 ± 0.020 | 1.000 ± 0.000 | 0.966 ± 0.034 |
| melbourne | 0.837 ± 0.006 | 0.675 ± 0.020 | 0.747 ± 0.010 | 0.015 ± 0.001 | 0.822 ± 0.005 | 0.015 ± 0.001 | 0.416 ± 0.019 | 0.153 ± 0.039 | 0.915 ± 0.012 | 0.938 ± 0.011 | 0.873 ± 0.025 | 0.756 ± 0.042 |
| nab | 0.917 ± 0.144 | 0.333 ± 0.167 | 0.462 ± 0.161 | 0.007 ± 0.011 | 0.698 ± 0.202 | 0.007 ± 0.011 | 0.333 ± 0.577 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.667 ± 0.577 | 0.667 ± 0.577 | 0.333 ± 0.577 |
| noaa_tides | 1.000 ± 0.000 | 0.667 ± 0.058 | 0.799 ± 0.042 | 0.000 ± 0.000 | 0.893 ± 0.037 | 0.000 ± 0.000 | 0.167 ± 0.289 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| sensor_community | 0.834 ± 0.020 | 0.711 ± 0.079 | 0.766 ± 0.053 | 0.015 ± 0.002 | 0.845 ± 0.032 | 0.015 ± 0.002 | 0.508 ± 0.198 | 0.151 ± 0.144 | 0.897 ± 0.090 | 0.897 ± 0.090 | 1.000 ± 0.000 | 0.833 ± 0.289 |
| traffic_speeds | 0.804 ± 0.107 | 0.580 ± 0.022 | 0.671 ± 0.031 | 0.017 ± 0.011 | 0.751 ± 0.053 | 0.017 ± 0.011 | 0.108 ± 0.054 | 0.216 ± 0.143 | 0.955 ± 0.031 | 1.000 ± 0.000 | 0.363 ± 0.064 | 0.838 ± 0.027 |
| uci_air_quality | 0.983 ± 0.019 | 0.645 ± 0.008 | 0.779 ± 0.011 | 0.001 ± 0.001 | 0.852 ± 0.005 | 0.001 ± 0.001 | 0.247 ± 0.055 | 0.033 ± 0.029 | 1.000 ± 0.000 | 0.951 ± 0.050 | 1.000 ± 0.000 | 0.633 ± 0.058 |
| uci_household | 1.000 ± 0.000 | 0.729 ± 0.008 | 0.843 ± 0.005 | 0.000 ± 0.000 | 0.879 ± 0.026 | 0.000 ± 0.000 | 0.426 ± 0.027 | 0.070 ± 0.023 | 1.000 ± 0.000 | 0.953 ± 0.040 | 0.984 ± 0.013 | 0.938 ± 0.036 |
| uci_load | 0.906 ± 0.019 | 0.747 ± 0.005 | 0.819 ± 0.010 | 0.009 ± 0.002 | 0.882 ± 0.003 | 0.009 ± 0.002 | 0.482 ± 0.020 | 0.101 ± 0.035 | 1.000 ± 0.000 | 0.941 ± 0.008 | 0.991 ± 0.002 | 0.967 ± 0.013 |
| uk_flood | 0.290 ± 0.009 | 0.862 ± 0.032 | 0.434 ± 0.011 | 0.235 ± 0.013 | 0.661 ± 0.006 | 0.235 ± 0.013 | 0.720 ± 0.044 | 0.593 ± 0.102 | 0.955 ± 0.037 | 0.992 ± 0.007 | 0.984 ± 0.019 | 0.927 ± 0.012 |
| uk_traffic | 1.000 ± 0.000 | 0.767 ± 0.058 | 0.867 ± 0.038 | 0.000 ± 0.000 | 0.930 ± 0.011 | 0.000 ± 0.000 | 0.667 ± 0.289 | 0.306 ± 0.048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.667 ± 0.333 |
| usgs | 1.000 ± 0.000 | 0.889 ± 0.192 | 0.933 ± 0.115 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | nan ± nan | nan ± nan | 1.000 ± 0.000 | nan ± nan | nan ± nan | nan ± nan |
```

## 5. Caveats

- **Injected drift is fast.** It builds within one window, while real drift (Intel
  Lab's batteries) takes about 2 weeks. A drift that slow moves a 24 h window far
  less than the drift injected here.
- **No evidence on real faults** (test 2). The model flags real-fault windows barely more
  often than clean ones. Two possible reasons, neither tested:
  - Intel's faults are values out of range, which the static checks catch live.
  - A 24 h window is too short for a 2-week battery decline.
- **The neighbour slope assumes one faulty sensor per cluster at a time.** A fault
  that hits a whole cluster at once (a shared power supply, a shared calibration)
  moves every slope together and is not seen as drift.
- **Array of Things gives about 10 days** (24 h blocks every 1,801 h). It is also the
  weakest source, held out (PR-AUC 0.445) and unseen (0.372), and the furthest over
  budget.
- **The budget holds pooled, not per source** (test 1): `array_of_things` 0.099 and
  `uk_flood` 0.048 per sensor-day. As unseen sources, `bellinge` (0.083), `uk_flood`
  (0.055) and `intel_lab` (0.048) are also over.
- **Live, slow sensors get only the static checks until the DB job lands.**
  `AnomalyDetector` now scores the fast sensors only. It logs the slow ones it leaves
  out, and nothing reads 24 h back from the database yet.
- **`AnomalyDetector.is_short` assumes 20 s windows** (`sample_count /
  window_seconds`). A live buffer that flushes by count rather than by time would
  route sensors on a wrong rate. Not confirmed with Dev.
- **`sensor_community` scores the same in tests 1 and 4**, to the last digit, in
  every seed. Leaving it out seems to change nothing in the fit, so it likely has no
  training rows of its own. Not checked.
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
