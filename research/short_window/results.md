# Short-window model: anomalies inside one 20 s window (#96, part 1)

## 1. Question

#13 split anomaly detection into a short-window model (20-60 s, the live stream) and a
long-window model (hours to days, from the database). This is the short one: a model
for the anomalies that show up within one 20 s window, trained on the only data fast
enough for such a window, and compared with the current model (section 4 of
`research/research.ipynb`, Intel Lab only) and with the other model families of
section 3.

**Short answer.**

- **The target is met:** 0.1 % false alarms on clean generator windows in test 2 and
  0.03 % in test 3 (budget 4 %), and a held-out grid PR-AUC far above the current
  model's (0.801 vs 0.076 at 1 s, 0.963 vs 0.077 at 100 ms). The current model flags
  every grid window (false alarms 1.000) and 88 % of clean generator windows.
- **Each source has its own threshold**, picked on its own validation windows with the
  model that is saved (section 2.1 shows why: a single pooled threshold, kept for a
  refitted model, missed most fast faults). On 100 ms data the model now catches 89 %
  of the faults at 1.2 % false alarms: 79 % of spikes, 50 % of noise, 92 % of
  oscillations (with the first threshold: 4 %, 3 %, 36 %).
- **1 s data stays hard:** 65 % of the faults at 2.0 % false alarms, but only 27 % of
  spikes, 29 % of noise and 14 % of oscillations. Its best validation F1 is 0.70; normal
  1 s windows often score high, so any threshold trades many false alarms for these
  kinds (at 0.5: 92-97 % of them, 18.5 % false alarms).
- **Live timing is the blocker.** With the 100 ms timestamps cut to whole seconds, as
  the Twin sends them, PR-AUC falls from 0.963 to 0.569 and, at the saved threshold, 34 %
  of normal windows are flagged. `PreProcess` orders a sensor's readings by
  (timestamp, value), so ten readings sharing a second lose their order.
- **It does not generalize to a source it never saw.** Trained without the source,
  PR-AUC is 0.176 on grid 1 s, 0.214 on grid 100 ms and 0.100 on the generator, and the
  pooled threshold of the other sources flags 59 % and 71 % of normal grid windows. The
  live Twin is such a source.
- **XGBoost stays the best family.** Anomaly-or-not PR-AUC on grid 1 s: XGBoost 0.870,
  logistic regression 0.433, Isolation Forest 0.349, LOF 0.208; on 100 ms 0.950, 0.665,
  0.363, 0.293. Isolation Forest does well only on the generator (0.843). #9's verdict on
  Intel Lab holds for short windows too.
- **Latency:** 114 ms (p50) and 140 ms (p99) for one window of 42 sensors x 200
  readings, well inside the 10 s between windows.
- **Recommendation:** not ready for the live pipeline yet. The threshold is fixed; what
  remains is the whole-second ordering in `PreProcess` and the generalization to new
  sources (section 5).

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
- **Split** (injection seed 0; seeds 1-2 within 0.1 %, and within 5 % for the gaps):

  | source | training | validation | test | dropped by the gaps |
  |---|---|---|---|---|
  | grid_frequency | 99,494 | 24,952 | 53,512 | 589 |
  | grid_frequency_100ms | 20,070 | 5,160 | 11,477 | 1,564 |
  | generator (runs 100-149) | 135,760 | 33,940 | runs 0-2 | 0 |

  - Each grid source is cut once in time: its first 70 % is for training, the last
    30 % tests. The last 20 % of the training windows validate (they pick the
    thresholds). The windows in the 2 h before each later part (one sampled block) are
    dropped, so no continuous stretch of signal lies on two sides.
  - Generator training runs use all their windows; the tested runs (0-2) never train.
  - No anomaly is cut in two: every fault lies inside one window, and a window is in
    one part only. Every kind is present on both sides of every source (checked by an
    assert).
- **Model:** section 4's (`BaselineModel.fit`: XGBoost, 100 trees, depth 6, balanced
  class weights, `feature_keys("none")`, classes `sensor_malfunction` and
  `not_sensor_data`), trained on the training windows and not refitted after the
  thresholds are picked. Thresholds: the best F1 on each source's validation windows,
  with this model's scores (section 7 found 0.5 far too low for this model). The
  `short-window` rows use each source's own threshold; `short-window, pooled threshold`
  uses one picked on all validation windows together; `short-window @ 0.5` is the same
  model at 0.5. Picked thresholds (seeds 0-2): grid 1 s 0.995-0.997, grid 100 ms
  0.86-0.96, generator 0.86-0.91. The seed-0 model is saved in `models/short_window/`
  (git-ignored) with `metrics.json` and loads with `AnomalyDetector.from_directory`; it
  keeps the 100 ms threshold (0.862), the rate of the Twin's live stream, since the
  detector holds one threshold.
- **Tests,** every cell mean ± sample sd over injection seeds 0-2:
  1. each grid source's held-out windows; for 100 ms also with the timestamps cut to
     whole seconds (`whole_second_window`), at the 100 ms threshold;
  2. section 5 (`evaluate_seed`, unchanged) on generator runs 0-2 with the generator's
     own labels (value faults `out_of_range`, `spoofed`, `stuck`; packet problems kept
     apart), run with the saved seed-0 model and its threshold;
  3. generator runs 0-2 through `LabelledWindows` with the injected kinds, every window.
- **Unseen source:** each source left out of training in turn (same recipe), scored on
  the same rows as the main model. A source the model never saw has no threshold of
  its own: the unseen rows use the pooled threshold of the other sources.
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
  section 4 model). Everything is seeded. This output took 1,879 s (31 minutes) on a
  16-CPU Windows machine (Python 3.12.12, XGBoost 3.4.1), after the first read of the
  two grid sources (about 10 minutes, then cached).

### 2.1 Why one pooled threshold failed

The first version picked one threshold on all validation windows together, then
refitted the model on all training windows and kept that threshold. On the 100 ms data
it caught 4 % of spikes, 3 % of noise and 36 % of oscillations. A check on injection
seed 0 (the section 8 functions, run once outside the notebook) separated two causes,
one per grid source. Test windows, recall / false alarms:

| source | thresholds: pooled / own | refitted model, pooled threshold | model the threshold was picked on, pooled | same model, own threshold |
|---|---|---|---|---|
| grid_frequency | 0.9952 / 0.9952 | 0.499 / 0.3 % | 0.675 / 2.3 % | 0.675 / 2.3 % |
| grid_frequency_100ms | 0.9952 / 0.8617 | 0.652 / 0.0 % | 0.657 / 0.0 % | 0.919 / 1.6 % |
| generator | 0.9952 / 0.9121 | 0.961 / 0.0 % | 0.956 / 0.0 % | 0.982 / 0.0 % |

- **1 s: the refit.** The pooled threshold is the 1 s source's own best one, but the
  refit moves the scores: the 90th percentile of normal 1 s test windows falls from 0.89
  to 0.63, so at 0.995 the refitted model drops from 68 % to 50 % of the faults (noise
  34 % to 5 %, oscillations 21 % to 5 %).
- **100 ms: pooling.** Its own best threshold is 0.86; the pooled one (0.995) comes
  from the 1 s and generator windows, the larger shares. Refitting changes little here.
- **One threshold for all sources, the best mean F1 over them (0.990)**, would be
  usable by the detector as is, but it does not help 100 ms enough (72 % of the
  faults) and costs 1 s false alarms (3.6 %).
- **The price of not refitting:** the refitted model ranks 1 s windows better (PR-AUC
  0.868 against 0.783 on seed 0): the last 20 % of the training windows are the closest
  in time to the test windows. A threshold that holds on the saved model is worth more
  than that ranking here.

## 3. Results

Output of `short_main()`, pasted verbatim.

```
model: models/short_window; settings: {"window_seconds": 20, "injection_seeds": [0, 1, 2], "generator_training_runs": [100, 149], "generator_evaluation_runs": [0, 1, 2], "generator_run_seconds": 3600, "gap_windows": {"grid_frequency": 360, "grid_frequency_100ms": 360}, "kinds": ["stuck", "spike", "noise", "oscillation", "spoof", "sine", "ramp", "pattern", "uniform"], "seconds": 1879}
latency, 42 sensors x 200 readings: {"sensors": 42.0, "readings": 8400.0, "p50_ms": 114.35975000495091, "p99_ms": 139.88970000646074}
target (false alarms <= 0.04, PR-AUC above): met=True
{
  "test 2 clean false alarms": 0.0011445616960986127,
  "test 3 false alarms": 0.0003248745631683666,
  "grid_frequency PR-AUC, short minus Intel-only": 0.7245746649800573,
  "grid_frequency_100ms PR-AUC, short minus Intel-only": 0.8853570885417148
}

## Test 1, grid_frequency

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 0.761 ± 0.023 | 0.648 ± 0.029 | 0.699 ± 0.007 | 0.020 ± 0.003 | 0.801 ± 0.016 | 0.923 ± 0.023 | 0.269 ± 0.108 | 0.286 ± 0.045 | 0.142 ± 0.054 | 0.840 ± 0.016 | 0.986 ± 0.006 | 0.943 ± 0.009 | 0.835 ± 0.040 | 0.763 ± 0.074 | 0.324 ± 0.044 | 0.451 ± 0.032 | 0.695 ± 0.011 | 0.889 ± 0.005 | 0.780 ± 0.005 |
| short-window, pooled threshold | 0.761 ± 0.023 | 0.648 ± 0.029 | 0.699 ± 0.007 | 0.020 ± 0.003 | 0.801 ± 0.016 | 0.923 ± 0.023 | 0.271 ± 0.107 | 0.288 ± 0.043 | 0.143 ± 0.054 | 0.840 ± 0.016 | 0.986 ± 0.006 | 0.943 ± 0.008 | 0.835 ± 0.040 | 0.763 ± 0.074 | 0.324 ± 0.044 | 0.452 ± 0.032 | 0.695 ± 0.010 | 0.890 ± 0.005 | 0.780 ± 0.005 |
| short-window @ 0.5 | 0.343 ± 0.009 | 0.977 ± 0.002 | 0.508 ± 0.009 | 0.185 ± 0.007 | 0.801 ± 0.016 | 1.000 ± 0.000 | 0.970 ± 0.002 | 0.939 ± 0.009 | 0.917 ± 0.004 | 0.998 ± 0.003 | 1.000 ± 0.000 | 0.999 ± 0.002 | 0.999 ± 0.001 | 0.203 ± 0.007 | 0.847 ± 0.005 | 0.327 ± 0.009 | 0.638 ± 0.022 | 0.958 ± 0.002 | 0.765 ± 0.016 |
| Intel-only (section 4) | 0.080 ± 0.000 | 0.884 ± 0.005 | 0.148 ± 0.001 | 1.000 ± 0.000 | 0.076 ± 0.001 | 0.055 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.035 ± 0.001 | 0.592 ± 0.022 | 0.065 ± 0.001 | 0.046 ± 0.001 | 0.221 ± 0.001 | 0.076 ± 0.001 |

## Test 1, grid_frequency_100ms

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 0.888 ± 0.051 | 0.891 ± 0.032 | 0.888 ± 0.009 | 0.012 ± 0.006 | 0.963 ± 0.002 | 0.977 ± 0.013 | 0.789 ± 0.118 | 0.502 ± 0.118 | 0.923 ± 0.017 | 0.997 ± 0.005 | 1.000 ± 0.000 | 0.998 ± 0.004 | 0.995 ± 0.009 | 0.778 ± 0.086 | 0.744 ± 0.067 | 0.756 ± 0.002 | 0.947 ± 0.008 | 0.988 ± 0.006 | 0.967 ± 0.005 |
| short-window, pooled threshold | 0.998 ± 0.002 | 0.624 ± 0.029 | 0.768 ± 0.021 | 0.000 ± 0.000 | 0.963 ± 0.002 | 0.903 ± 0.036 | 0.065 ± 0.053 | 0.034 ± 0.024 | 0.330 ± 0.118 | 0.945 ± 0.014 | 1.000 ± 0.000 | 0.941 ± 0.006 | 0.877 ± 0.090 | 0.985 ± 0.010 | 0.287 ± 0.030 | 0.444 ± 0.035 | 0.967 ± 0.005 | 0.936 ± 0.026 | 0.951 ± 0.011 |
| short-window @ 0.5 | 0.678 ± 0.017 | 0.968 ± 0.008 | 0.797 ± 0.009 | 0.047 ± 0.003 | 0.963 ± 0.002 | 0.987 ± 0.005 | 0.951 ± 0.022 | 0.845 ± 0.018 | 0.986 ± 0.018 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.004 | 1.000 ± 0.000 | 0.499 ± 0.019 | 0.896 ± 0.010 | 0.641 ± 0.013 | 0.939 ± 0.012 | 0.988 ± 0.006 | 0.963 ± 0.007 |
| Intel-only (section 4) | 0.083 ± 0.004 | 0.885 ± 0.006 | 0.151 ± 0.006 | 1.000 ± 0.000 | 0.077 ± 0.005 | 0.039 ± 0.015 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.016 ± 0.009 | 0.022 ± 0.012 | 0.018 ± 0.010 | 0.036 ± 0.002 | 0.733 ± 0.011 | 0.069 ± 0.003 |
| short-window, whole-second timestamps | 0.208 ± 0.032 | 0.844 ± 0.038 | 0.332 ± 0.040 | 0.338 ± 0.092 | 0.569 ± 0.036 | 0.990 ± 0.004 | 0.974 ± 0.021 | 0.968 ± 0.036 | 0.929 ± 0.066 | 0.861 ± 0.127 | 0.033 ± 0.057 | 1.000 ± 0.000 | 0.995 ± 0.009 | 0.147 ± 0.033 | 0.766 ± 0.051 | 0.245 ± 0.044 | 0.141 ± 0.007 | 0.398 ± 0.011 | 0.208 ± 0.009 |

## Test 3, generator

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 0.997 ± 0.001 | 0.982 ± 0.002 | 0.989 ± 0.001 | 0.000 ± 0.000 | 0.999 ± 0.000 | 0.859 ± 0.002 | 1.000 ± 0.000 | 0.991 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.005 | 1.000 ± 0.000 | 0.992 ± 0.005 | 0.958 ± 0.003 | 0.974 ± 0.001 | 0.994 ± 0.002 | 0.998 ± 0.002 | 0.996 ± 0.001 |
| short-window, pooled threshold | 1.000 ± 0.000 | 0.955 ± 0.006 | 0.977 ± 0.003 | 0.000 ± 0.000 | 0.999 ± 0.000 | 0.718 ± 0.026 | 1.000 ± 0.000 | 0.959 ± 0.021 | 0.992 ± 0.008 | 0.995 ± 0.009 | 1.000 ± 0.000 | 0.949 ± 0.016 | 1.000 ± 0.000 | 0.998 ± 0.003 | 0.916 ± 0.010 | 0.955 ± 0.004 | 0.995 ± 0.001 | 0.986 ± 0.005 | 0.990 ± 0.002 |
| short-window @ 0.5 | 0.968 ± 0.003 | 0.994 ± 0.003 | 0.980 ± 0.002 | 0.003 ± 0.000 | 0.999 ± 0.000 | 0.951 ± 0.020 | 1.000 ± 0.000 | 0.993 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.935 ± 0.005 | 0.980 ± 0.008 | 0.957 ± 0.001 | 0.992 ± 0.002 | 0.999 ± 0.002 | 0.996 ± 0.001 |
| Intel-only (section 4) | 0.086 ± 0.004 | 0.810 ± 0.025 | 0.155 ± 0.006 | 0.871 ± 0.001 | 0.214 ± 0.036 | 0.752 ± 0.049 | 0.843 ± 0.010 | 0.959 ± 0.004 | 0.974 ± 0.013 | 0.957 ± 0.021 | 0.125 ± 0.040 | 0.959 ± 0.008 | 1.000 ± 0.000 | 0.047 ± 0.003 | 0.883 ± 0.015 | 0.089 ± 0.006 | 0.640 ± 0.061 | 0.296 ± 0.055 | 0.405 ± 0.063 |

## Test 3, spoofed_data rule

| | recall_spoof | normal_flagged | not_checked |
|---|---|---|---|
| StaticCheck.spoofed_data | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Unseen source

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grid_frequency: seen | 0.761 ± 0.023 | 0.648 ± 0.029 | 0.699 ± 0.007 | 0.020 ± 0.003 | 0.801 ± 0.016 | 0.923 ± 0.023 | 0.269 ± 0.108 | 0.286 ± 0.045 | 0.142 ± 0.054 | 0.840 ± 0.016 | 0.986 ± 0.006 | 0.943 ± 0.009 | 0.835 ± 0.040 | 0.763 ± 0.074 | 0.324 ± 0.044 | 0.451 ± 0.032 | 0.695 ± 0.011 | 0.889 ± 0.005 | 0.780 ± 0.005 |
| grid_frequency: unseen | 0.043 ± 0.005 | 0.265 ± 0.026 | 0.074 ± 0.007 | 0.587 ± 0.097 | 0.176 ± 0.019 | 0.999 ± 0.001 | 0.142 ± 0.197 | 0.020 ± 0.022 | 0.079 ± 0.082 | 0.022 ± 0.030 | 0.897 ± 0.110 | 0.002 ± 0.002 | 0.002 ± 0.003 | 0.579 ± 0.346 | 0.275 ± 0.052 | 0.345 ± 0.028 | 0.019 ± 0.005 | 0.222 ± 0.027 | 0.035 ± 0.008 |
| grid_frequency_100ms: seen | 0.888 ± 0.051 | 0.891 ± 0.032 | 0.888 ± 0.009 | 0.012 ± 0.006 | 0.963 ± 0.002 | 0.977 ± 0.013 | 0.789 ± 0.118 | 0.502 ± 0.118 | 0.923 ± 0.017 | 0.997 ± 0.005 | 1.000 ± 0.000 | 0.998 ± 0.004 | 0.995 ± 0.009 | 0.778 ± 0.086 | 0.744 ± 0.067 | 0.756 ± 0.002 | 0.947 ± 0.008 | 0.988 ± 0.006 | 0.967 ± 0.005 |
| grid_frequency_100ms: unseen | 0.104 ± 0.012 | 0.799 ± 0.069 | 0.184 ± 0.017 | 0.712 ± 0.168 | 0.214 ± 0.069 | 0.977 ± 0.026 | 0.744 ± 0.148 | 0.840 ± 0.095 | 0.919 ± 0.066 | 0.923 ± 0.100 | 0.185 ± 0.313 | 0.857 ± 0.099 | 0.970 ± 0.026 | 0.083 ± 0.055 | 0.611 ± 0.210 | 0.134 ± 0.066 | 0.159 ± 0.134 | 0.464 ± 0.146 | 0.199 ± 0.105 |
| generator: seen | 0.997 ± 0.001 | 0.982 ± 0.002 | 0.989 ± 0.001 | 0.000 ± 0.000 | 0.999 ± 0.000 | 0.859 ± 0.002 | 1.000 ± 0.000 | 0.991 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.005 | 1.000 ± 0.000 | 0.992 ± 0.005 | 0.958 ± 0.003 | 0.974 ± 0.001 | 0.994 ± 0.002 | 0.998 ± 0.002 | 0.996 ± 0.001 |
| generator: unseen | 0.077 ± 0.001 | 0.118 ± 0.003 | 0.093 ± 0.001 | 0.143 ± 0.001 | 0.100 ± 0.008 | 0.939 ± 0.011 | 0.066 ± 0.038 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.077 ± 0.001 | 0.242 ± 0.017 | 0.116 ± 0.003 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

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
| short-window / model | 0.987 ± 0.001 | 0.860 ± 0.018 | 0.919 ± 0.010 | 0.001 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.688 ± 0.015 |
| short-window / rules | 0.658 ± 0.043 | 0.693 ± 0.034 | 0.675 ± 0.037 | 0.038 ± 0.003 | 1.000 ± 0.000 | 0.091 ± 0.030 | 0.907 ± 0.015 |
| short-window / rules + model | 0.726 ± 0.030 | 0.962 ± 0.006 | 0.827 ± 0.017 | 0.038 ± 0.003 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.915 ± 0.018 |
| Intel-only (section 4) / model | 0.071 ± 0.004 | 0.640 ± 0.026 | 0.127 ± 0.007 | 0.882 ± 0.003 | 0.780 ± 0.062 | 0.742 ± 0.054 | 0.469 ± 0.030 |
| Intel-only (section 4) / rules | 0.658 ± 0.043 | 0.693 ± 0.034 | 0.675 ± 0.037 | 0.038 ± 0.003 | 1.000 ± 0.000 | 0.091 ± 0.030 | 0.907 ± 0.015 |
| Intel-only (section 4) / rules + model | 0.097 ± 0.007 | 0.923 ± 0.011 | 0.176 ± 0.012 | 0.897 ± 0.002 | 1.000 ± 0.000 | 0.806 ± 0.036 | 0.951 ± 0.017 |

## Test 2, Model by sensor type

| | positive_share | precision | recall | f1 | false_alarms | pr_auc |
|---|---|---|---|---|---|---|
| short-window / all | 0.095 ± 0.006 | 0.987 ± 0.001 | 0.860 ± 0.018 | 0.919 ± 0.010 | 0.001 ± 0.000 | 0.942 ± 0.002 |
| short-window / water_level | 0.095 ± 0.010 | 0.947 ± 0.005 | 0.844 ± 0.010 | 0.893 ± 0.004 | 0.005 ± 0.000 | 0.912 ± 0.017 |
| short-window / rainfall | 0.083 ± 0.016 | 1.000 ± 0.000 | 0.794 ± 0.056 | 0.885 ± 0.035 | 0.000 ± 0.000 | 0.951 ± 0.019 |
| short-window / temperature | 0.092 ± 0.009 | 1.000 ± 0.000 | 0.902 ± 0.045 | 0.948 ± 0.025 | 0.000 ± 0.000 | 0.966 ± 0.006 |
| short-window / traffic_flow | 0.109 ± 0.003 | 1.000 ± 0.000 | 0.885 ± 0.024 | 0.939 ± 0.014 | 0.000 ± 0.000 | 0.974 ± 0.009 |
| Intel-only (section 4) / all | 0.095 ± 0.006 | 0.071 ± 0.004 | 0.640 ± 0.026 | 0.127 ± 0.007 | 0.882 ± 0.003 | 0.108 ± 0.009 |
| Intel-only (section 4) / water_level | 0.095 ± 0.010 | 0.058 ± 0.012 | 0.366 ± 0.043 | 0.101 ± 0.018 | 0.620 ± 0.014 | 0.072 ± 0.010 |
| Intel-only (section 4) / rainfall | 0.083 ± 0.016 | 0.062 ± 0.004 | 0.714 ± 0.093 | 0.113 ± 0.005 | 0.972 ± 0.004 | 0.105 ± 0.038 |
| Intel-only (section 4) / temperature | 0.092 ± 0.009 | 0.073 ± 0.010 | 0.737 ± 0.031 | 0.132 ± 0.017 | 0.958 ± 0.007 | 0.125 ± 0.029 |
| Intel-only (section 4) / traffic_flow | 0.109 ± 0.003 | 0.085 ± 0.005 | 0.746 ± 0.052 | 0.153 ± 0.010 | 0.980 ± 0.007 | 0.130 ± 0.024 |

## Test 2, Share flagged among windows without a value fault

| | model | rules |
|---|---|---|
| short-window / clean | 0.001 ± 0.000 | 0.037 ± 0.003 |
| short-window / duplicate | 0.000 ± 0.000 | 0.029 ± 0.018 |
| short-window / replayed | 0.000 ± 0.000 | 0.067 ± 0.040 |
| short-window / out_of_order | 0.000 ± 0.000 | 0.036 ± 0.015 |
| short-window / packet_gap | 0.007 ± 0.006 | 0.026 ± 0.024 |
| Intel-only (section 4) / clean | 0.884 ± 0.003 | 0.037 ± 0.003 |
| Intel-only (section 4) / duplicate | 0.842 ± 0.049 | 0.029 ± 0.018 |
| Intel-only (section 4) / replayed | 0.867 ± 0.029 | 0.067 ± 0.040 |
| Intel-only (section 4) / out_of_order | 0.819 ± 0.017 | 0.036 ± 0.015 |
| Intel-only (section 4) / packet_gap | 0.948 ± 0.017 | 0.026 ± 0.024 |

## Test 2, Model threshold sweep, all sensor types

| | precision | recall | f1 | false_alarms |
|---|---|---|---|---|
| short-window / 0.1 | 0.851 ± 0.017 | 0.892 ± 0.010 | 0.871 ± 0.009 | 0.016 ± 0.001 |
| short-window / 0.2 | 0.904 ± 0.009 | 0.886 ± 0.011 | 0.895 ± 0.005 | 0.010 ± 0.000 |
| short-window / 0.3 | 0.923 ± 0.015 | 0.883 ± 0.009 | 0.903 ± 0.007 | 0.008 ± 0.001 |
| short-window / 0.4 | 0.941 ± 0.013 | 0.880 ± 0.009 | 0.910 ± 0.006 | 0.006 ± 0.001 |
| short-window / 0.5 | 0.954 ± 0.013 | 0.877 ± 0.009 | 0.914 ± 0.009 | 0.004 ± 0.001 |
| short-window / 0.6 | 0.966 ± 0.007 | 0.873 ± 0.009 | 0.917 ± 0.007 | 0.003 ± 0.000 |
| short-window / 0.7 | 0.979 ± 0.006 | 0.865 ± 0.015 | 0.918 ± 0.010 | 0.002 ± 0.000 |
| short-window / 0.8 | 0.983 ± 0.004 | 0.863 ± 0.016 | 0.919 ± 0.010 | 0.002 ± 0.000 |
| short-window / 0.9 | 0.993 ± 0.001 | 0.854 ± 0.018 | 0.918 ± 0.011 | 0.001 ± 0.000 |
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

- **The sources score differently.** Grid windows are z-scored inside each window (grid
  frequency has no range), generator windows are scaled by their range; `has_range`,
  `sample_count` (20 or 200), the spatial columns (0 on grid, which has no locations) and
  `mean` (always 0 when z-scored) all tell the sources apart. The model can learn one
  rule per source, which the unseen-source rows suggest it does; that is also why each
  source needs its own threshold.
- **The saved model holds one threshold.** `AnomalyDetector` applies one threshold to
  every sensor; the saved one is the 100 ms source's (0.862). On 1 s windows it would
  flag far more than the 1 s threshold does. Per-source thresholds in the live
  detector need a way to tell which threshold a sensor gets (by its rate, for example):
  a change to the detector, not made here.
- **The generator test is not independent.** The generator now trains, and every run
  follows the same per-type waves (seeds change only offsets and noise), so the 50
  training runs are near-repeats of the tested ones. Test 2 and 3's near-perfect scores
  say little about new sensors; the unseen-source row (PR-AUC 0.100) is the honest one.
- **Packet counters never train.** Every training window is free of packet problems,
  so `duplicate_count` and the other counters are always 0 there. Test 2 shows the
  model barely reacts to them (0-0.7 % of packet-problem windows flagged), but it has
  learned nothing from them.
- **The spoof check cannot run on grid** (no ranges, no locations). On the generator it
  runs on every window and never fires: the injected spoofs (3-6 normal spreads) stay
  far below its fixed 0.2 range-delta.
- **The 100 ms data is four stations** recorded in 2019; the 1 s data 25 stations. With
  5,160 validation windows a seed, the 100 ms threshold varies between seeds
  (0.86-0.96).
- **#66 noise cleaning** would smooth exactly the `noise`, `spike` and `oscillation`
  faults this model is for; the per-kind recall here is the baseline #66's filters are
  compared against.

## 5. What next

1. **Order readings by `packet_order` within a second in `PreProcess`** (and spread them
   over it) before the model is wired to the Twin: whole-second timestamps nearly halve
   the PR-AUC on 100 ms data and flag a third of the normal windows.
2. **Generalization to new sources** is the open problem for the live stream; the
   relative features of section 7 (type-noise scaling, neighbour fusion) helped on
   unseen types there and are the first thing to try here.
3. **Per-source thresholds in the detector** (e.g. keyed by the sensor's rate) when the
   model is wired; until then the saved threshold fits 10 readings/s streams only.
4. Tune XGBoost on the validation split (section 7: 300 trees of depth 8 added about
   0.05 PR-AUC on Intel Lab); on 1 s data, look for features that separate noise and
   oscillation from normal 1 s variation.
5. A 60 s window (the lead allows 20-60 s) needs the live buffer changed first.
6. When wiring, record the window length in `meta.json`, so a detector cannot be
   loaded for windows it was not trained on.
7. #66: test the noise filters against these per-kind recalls and false alarms.
