# Short-window model: anomalies inside one 20 s window (#96, part 1)

## 1. Question

#13 split anomaly detection into a short-window model (20-60 s, the live stream) and a
long-window model (hours to days, from the database). This is the short one: a model
for the anomalies that show up within one 20 s window, trained on the only data fast
enough for such a window, and compared with the current model (section 4 of
`research/research.ipynb`, Intel Lab only) and with the other model families of
section 3.

**Short answer.**

- **The target is met:** 0.2 % false alarms on clean generator windows in test 2 and
  0.06 % in test 3 (budget 4 %), and a held-out grid PR-AUC far above the current
  model's (0.817 vs 0.076 at 1 s, 0.962 vs 0.077 at 100 ms). The current model flags
  every grid window (false alarms 1.000) and 88 % of clean generator windows.
- **100 ms data works well:** 88 % of the faults at 1.2 % false alarms; 76 % of
  spikes, 50 % of noise, 90 % of oscillations, 98 % of stuck values.
- **1 s data stays hard with today's features:** 65 % of the faults at 1.9 % false
  alarms, but only 25 % of spikes, 28 % of noise and 15 % of oscillations.
- **Generalization improves a lot with other features** (section 4.2; notebook
  research, not yet in the saved model): every window scaled the same way (robust z,
  which drops the columns that name the source), shape features and `haar` at the
  sensor's own rate lift the mean unseen-source PR-AUC from 0.161 to 0.574 (grid 1 s
  from 0.193 to 0.786, grid 100 ms from 0.191 to 0.739; the generator stays low,
  0.198), and raise the grid sources' in-source scores too (1 s 0.809 to 0.890,
  100 ms 0.964 to 0.988; validation windows).
- **The saved model now applies a threshold per sampling rate** (1 reading/s: the 1 s
  source's, 10 readings/s: the 100 ms source's), which `AnomalyDetector` picks from each
  window's readings per second.
- **XGBoost stays the best family** (PR-AUC on grid 1 s 0.874, logistic regression
  0.457, Isolation Forest 0.350, LOF 0.215), and its default settings are as good as
  any tuned ones.
- **Latency:** 103 ms (p50) and 106 ms (p99) for one window of 42 located sensors x 200
  readings, the neighbour search included; well inside the 10 s between windows.
- **Recommendation:** not ready for the live pipeline yet: the saved model still uses
  today's features and does not generalize to a source it never saw (PR-AUC 0.10-0.21).
  Moving section 4.2's winning features into `PreProcess` is the next step
  (section 6).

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
    100-109 train (10 runs: section 4.1); runs 0-2 (section 5's seeds) are only
    tested.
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
  | generator (runs 100-109) | 27,152 | 6,788 | runs 0-2 | 0 |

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
  model at 0.5; `short-window, rate threshold` uses the threshold of the source's
  sampling rate, as the detector would (the generator runs at 1 reading/s, so it gets
  the 1 s source's). Picked thresholds (seeds 0-2): grid 1 s 0.996-0.998, grid 100 ms
  0.79-0.94, generator 0.84-0.91. The seed-0 model is saved in `models/short_window/`
  (git-ignored) with `metrics.json` and loads with `AnomalyDetector.from_directory`.
  It holds a threshold per sampling rate (1 reading/s 0.996, 10 readings/s 0.794, from
  the real grid sources only; the generator picks none) and the 100 ms one as its
  single threshold, for a window of an unknown rate. XGBoost settings: its defaults
  (section 4.3).
- **Tests,** every cell mean ± sample sd over injection seeds 0-2:
  1. each grid source's held-out windows; for 100 ms also with the timestamps cut to
     whole seconds (`whole_second_window`), at the 100 ms threshold;
  2. section 5 (`evaluate_seed`, unchanged) on generator runs 0-2 with the generator's
     own labels (value faults `out_of_range`, `spoofed`, `stuck`; packet problems kept
     apart), run with the saved seed-0 model through `AnomalyDetector`, so at the
     1 reading/s threshold;
  3. generator runs 0-2 through `LabelledWindows` with the injected kinds, every window.
- **Unseen source:** each source left out of training in turn (same recipe), scored on
  the same rows as the main model. A source the model never saw has no threshold of
  its own: the unseen rows use the pooled threshold of the other sources.
- **Model families:** section 3's `EXPLORE_MODELS` unchanged (Isolation Forest and LOF,
  5 seeds each; binary XGBoost; logistic regression), anomaly or not, fitted on the same
  training rows. PR-AUC is the comparison that does not depend on a threshold; the
  other columns are at each model's own cut (the training fault share for Isolation
  Forest and LOF, 0.5 for the others).
- **Compared model:** the Intel-only model of the notebook's section 4
  (`models/anomaly_baseline`).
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
  section 4 model). Everything is seeded. Each seed's windows are built once (about
  10 minutes) and cached in `~/.cache/guardian_layer/short_tables/`; with the cache this
  output took 254 s on a 16-CPU Windows machine (Python 3.12.12, XGBoost 3.4.1).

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
model: models/short_window; settings: {"window_seconds": 20, "injection_seeds": [0, 1, 2], "generator_training_runs": [100, 109], "generator_evaluation_runs": [0, 1, 2], "generator_run_seconds": 3600, "gap_windows": {"grid_frequency": 360, "grid_frequency_100ms": 360}, "kinds": ["stuck", "spike", "noise", "oscillation", "spoof", "sine", "ramp", "pattern", "uniform"], "seconds": 254}
latency, 42 sensors x 200 readings: {"sensors": 42.0, "readings": 8400.0, "p50_ms": 102.57064999314025, "p99_ms": 106.42325199965853}
target (false alarms <= 0.04, PR-AUC above): met=True
{
  "test 2 clean false alarms": 0.0017130216339124574,
  "test 3 false alarms": 0.0006497569440902025,
  "grid_frequency PR-AUC, short minus Intel-only": 0.7405124769421015,
  "grid_frequency_100ms PR-AUC, short minus Intel-only": 0.8846643963431037
}

## Test 1, grid_frequency

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 0.773 ± 0.017 | 0.649 ± 0.021 | 0.706 ± 0.008 | 0.019 ± 0.002 | 0.817 ± 0.006 | 0.921 ± 0.001 | 0.246 ± 0.063 | 0.279 ± 0.041 | 0.151 ± 0.040 | 0.894 ± 0.018 | 0.994 ± 0.002 | 0.935 ± 0.013 | 0.819 ± 0.030 | 0.777 ± 0.045 | 0.321 ± 0.023 | 0.453 ± 0.016 | 0.708 ± 0.018 | 0.899 ± 0.009 | 0.792 ± 0.011 |
| short-window, pooled threshold | 0.743 ± 0.008 | 0.712 ± 0.009 | 0.727 ± 0.004 | 0.024 ± 0.001 | 0.817 ± 0.006 | 0.933 ± 0.010 | 0.418 ± 0.025 | 0.373 ± 0.016 | 0.242 ± 0.026 | 0.935 ± 0.011 | 0.994 ± 0.002 | 0.956 ± 0.011 | 0.881 ± 0.005 | 0.704 ± 0.008 | 0.400 ± 0.017 | 0.510 ± 0.016 | 0.682 ± 0.017 | 0.923 ± 0.005 | 0.784 ± 0.011 |
| short-window, rate threshold | 0.773 ± 0.017 | 0.649 ± 0.021 | 0.706 ± 0.008 | 0.019 ± 0.002 | 0.817 ± 0.006 | 0.921 ± 0.001 | 0.246 ± 0.063 | 0.279 ± 0.041 | 0.151 ± 0.040 | 0.894 ± 0.018 | 0.994 ± 0.002 | 0.935 ± 0.013 | 0.819 ± 0.030 | 0.777 ± 0.045 | 0.321 ± 0.023 | 0.453 ± 0.016 | 0.708 ± 0.018 | 0.899 ± 0.009 | 0.792 ± 0.011 |
| short-window @ 0.5 | 0.353 ± 0.005 | 0.975 ± 0.001 | 0.518 ± 0.005 | 0.177 ± 0.002 | 0.817 ± 0.006 | 0.999 ± 0.001 | 0.961 ± 0.007 | 0.929 ± 0.004 | 0.915 ± 0.006 | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.999 ± 0.001 | 0.210 ± 0.005 | 0.845 ± 0.005 | 0.337 ± 0.006 | 0.642 ± 0.015 | 0.954 ± 0.005 | 0.767 ± 0.011 |
| Intel-only (section 4) | 0.080 ± 0.000 | 0.884 ± 0.005 | 0.148 ± 0.001 | 1.000 ± 0.000 | 0.076 ± 0.001 | 0.055 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.035 ± 0.001 | 0.592 ± 0.022 | 0.065 ± 0.001 | 0.046 ± 0.001 | 0.221 ± 0.001 | 0.076 ± 0.001 |

## Test 1, grid_frequency_100ms

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 0.887 ± 0.052 | 0.884 ± 0.029 | 0.885 ± 0.013 | 0.012 ± 0.007 | 0.962 ± 0.003 | 0.982 ± 0.009 | 0.757 ± 0.091 | 0.502 ± 0.135 | 0.903 ± 0.018 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.004 | 0.993 ± 0.013 | 0.774 ± 0.084 | 0.740 ± 0.048 | 0.753 ± 0.017 | 0.960 ± 0.016 | 0.991 ± 0.007 | 0.975 ± 0.006 |
| short-window, pooled threshold | 0.998 ± 0.002 | 0.666 ± 0.019 | 0.799 ± 0.014 | 0.000 ± 0.000 | 0.962 ± 0.003 | 0.924 ± 0.027 | 0.120 ± 0.042 | 0.034 ± 0.030 | 0.495 ± 0.050 | 0.992 ± 0.008 | 1.000 ± 0.000 | 0.957 ± 0.025 | 0.921 ± 0.066 | 0.986 ± 0.006 | 0.349 ± 0.021 | 0.516 ± 0.024 | 0.975 ± 0.013 | 0.965 ± 0.014 | 0.970 ± 0.002 |
| short-window, rate threshold | 0.887 ± 0.052 | 0.884 ± 0.029 | 0.885 ± 0.013 | 0.012 ± 0.007 | 0.962 ± 0.003 | 0.982 ± 0.009 | 0.757 ± 0.091 | 0.502 ± 0.135 | 0.903 ± 0.018 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.004 | 0.993 ± 0.013 | 0.774 ± 0.084 | 0.740 ± 0.048 | 0.753 ± 0.017 | 0.960 ± 0.016 | 0.991 ± 0.007 | 0.975 ± 0.006 |
| short-window @ 0.5 | 0.703 ± 0.023 | 0.965 ± 0.007 | 0.814 ± 0.013 | 0.041 ± 0.003 | 0.962 ± 0.003 | 0.987 ± 0.005 | 0.942 ± 0.026 | 0.842 ± 0.008 | 0.972 ± 0.028 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.004 | 1.000 ± 0.000 | 0.529 ± 0.023 | 0.897 ± 0.021 | 0.665 ± 0.016 | 0.952 ± 0.015 | 0.991 ± 0.006 | 0.971 ± 0.005 |
| Intel-only (section 4) | 0.083 ± 0.004 | 0.885 ± 0.006 | 0.151 ± 0.006 | 1.000 ± 0.000 | 0.077 ± 0.005 | 0.039 ± 0.015 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.016 ± 0.009 | 0.022 ± 0.012 | 0.018 ± 0.010 | 0.036 ± 0.002 | 0.733 ± 0.011 | 0.069 ± 0.003 |
| short-window, whole-second timestamps | 0.584 ± 0.051 | 0.706 ± 0.071 | 0.636 ± 0.008 | 0.053 ± 0.018 | 0.696 ± 0.008 | 0.969 ± 0.013 | 0.383 ± 0.039 | 0.593 ± 0.099 | 0.664 ± 0.102 | 0.950 ± 0.025 | 0.237 ± 0.403 | 0.970 ± 0.015 | 0.932 ± 0.029 | 0.369 ± 0.059 | 0.574 ± 0.035 | 0.446 ± 0.037 | 0.812 ± 0.032 | 0.685 ± 0.109 | 0.741 ± 0.076 |

## Test 3, generator

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short-window | 0.993 ± 0.002 | 0.977 ± 0.002 | 0.985 ± 0.001 | 0.001 ± 0.000 | 0.997 ± 0.001 | 0.846 ± 0.011 | 1.000 ± 0.000 | 0.972 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.983 ± 0.021 | 1.000 ± 0.000 | 0.981 ± 0.009 | 0.947 ± 0.004 | 0.964 ± 0.006 | 0.991 ± 0.002 | 0.992 ± 0.007 | 0.992 ± 0.004 |
| short-window, pooled threshold | 1.000 ± 0.000 | 0.933 ± 0.002 | 0.965 ± 0.001 | 0.000 ± 0.000 | 0.997 ± 0.001 | 0.724 ± 0.023 | 1.000 ± 0.000 | 0.936 ± 0.017 | 0.989 ± 0.004 | 0.955 ± 0.033 | 0.995 ± 0.004 | 0.822 ± 0.074 | 1.000 ± 0.000 | 0.995 ± 0.005 | 0.909 ± 0.005 | 0.950 ± 0.003 | 0.992 ± 0.002 | 0.945 ± 0.009 | 0.968 ± 0.005 |
| short-window, rate threshold | 1.000 ± 0.000 | 0.908 ± 0.018 | 0.952 ± 0.010 | 0.000 ± 0.000 | 0.997 ± 0.001 | 0.682 ± 0.037 | 0.983 ± 0.023 | 0.915 ± 0.007 | 0.972 ± 0.029 | 0.907 ± 0.051 | 0.995 ± 0.004 | 0.749 ± 0.101 | 1.000 ± 0.000 | 0.996 ± 0.004 | 0.886 ± 0.023 | 0.938 ± 0.014 | 0.993 ± 0.001 | 0.918 ± 0.017 | 0.954 ± 0.009 |
| short-window @ 0.5 | 0.971 ± 0.007 | 0.986 ± 0.002 | 0.978 ± 0.004 | 0.003 ± 0.001 | 0.997 ± 0.001 | 0.892 ± 0.026 | 1.000 ± 0.000 | 0.991 ± 0.015 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.994 ± 0.006 | 1.000 ± 0.000 | 0.940 ± 0.015 | 0.962 ± 0.007 | 0.951 ± 0.009 | 0.988 ± 0.003 | 0.995 ± 0.005 | 0.991 ± 0.004 |
| Intel-only (section 4) | 0.086 ± 0.004 | 0.810 ± 0.025 | 0.155 ± 0.006 | 0.871 ± 0.001 | 0.214 ± 0.036 | 0.752 ± 0.049 | 0.843 ± 0.010 | 0.959 ± 0.004 | 0.974 ± 0.013 | 0.957 ± 0.021 | 0.125 ± 0.040 | 0.959 ± 0.008 | 1.000 ± 0.000 | 0.047 ± 0.003 | 0.883 ± 0.015 | 0.089 ± 0.006 | 0.640 ± 0.061 | 0.296 ± 0.055 | 0.405 ± 0.063 |

## Test 3, spoofed_data rule

| | recall_spoof | normal_flagged | not_checked |
|---|---|---|---|
| StaticCheck.spoofed_data | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Unseen source

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grid_frequency: seen | 0.773 ± 0.017 | 0.649 ± 0.021 | 0.706 ± 0.008 | 0.019 ± 0.002 | 0.817 ± 0.006 | 0.921 ± 0.001 | 0.246 ± 0.063 | 0.279 ± 0.041 | 0.151 ± 0.040 | 0.894 ± 0.018 | 0.994 ± 0.002 | 0.935 ± 0.013 | 0.819 ± 0.030 | 0.777 ± 0.045 | 0.321 ± 0.023 | 0.453 ± 0.016 | 0.708 ± 0.018 | 0.899 ± 0.009 | 0.792 ± 0.011 |
| grid_frequency: unseen | 0.046 ± 0.016 | 0.295 ± 0.055 | 0.079 ± 0.026 | 0.631 ± 0.108 | 0.174 ± 0.020 | 1.000 ± 0.000 | 0.292 ± 0.209 | 0.094 ± 0.067 | 0.123 ± 0.081 | 0.036 ± 0.028 | 0.730 ± 0.332 | 0.008 ± 0.009 | 0.104 ± 0.099 | 0.426 ± 0.329 | 0.351 ± 0.097 | 0.318 ± 0.074 | 0.017 ± 0.009 | 0.182 ± 0.080 | 0.030 ± 0.017 |
| grid_frequency_100ms: seen | 0.887 ± 0.052 | 0.884 ± 0.029 | 0.885 ± 0.013 | 0.012 ± 0.007 | 0.962 ± 0.003 | 0.982 ± 0.009 | 0.757 ± 0.091 | 0.502 ± 0.135 | 0.903 ± 0.018 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.004 | 0.993 ± 0.013 | 0.774 ± 0.084 | 0.740 ± 0.048 | 0.753 ± 0.017 | 0.960 ± 0.016 | 0.991 ± 0.007 | 0.975 ± 0.006 |
| grid_frequency_100ms: unseen | 0.105 ± 0.019 | 0.722 ± 0.020 | 0.183 ± 0.028 | 0.639 ± 0.116 | 0.213 ± 0.031 | 0.982 ± 0.016 | 0.649 ± 0.074 | 0.881 ± 0.056 | 0.880 ± 0.035 | 0.832 ± 0.042 | 0.005 ± 0.009 | 0.612 ± 0.135 | 0.970 ± 0.029 | 0.074 ± 0.022 | 0.635 ± 0.111 | 0.131 ± 0.033 | 0.152 ± 0.141 | 0.386 ± 0.166 | 0.191 ± 0.142 |
| generator: seen | 0.993 ± 0.002 | 0.977 ± 0.002 | 0.985 ± 0.001 | 0.001 ± 0.000 | 0.997 ± 0.001 | 0.846 ± 0.011 | 1.000 ± 0.000 | 0.972 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.983 ± 0.021 | 1.000 ± 0.000 | 0.981 ± 0.009 | 0.947 ± 0.004 | 0.964 ± 0.006 | 0.991 ± 0.002 | 0.992 ± 0.007 | 0.992 ± 0.004 |
| generator: unseen | 0.077 ± 0.001 | 0.118 ± 0.003 | 0.093 ± 0.001 | 0.143 ± 0.001 | 0.100 ± 0.008 | 0.939 ± 0.011 | 0.066 ± 0.038 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.077 ± 0.001 | 0.242 ± 0.017 | 0.116 ± 0.003 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Model families: Test 1, grid_frequency

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | 0.779 ± 0.083 | 0.101 ± 0.023 | 0.177 ± 0.034 | 0.003 ± 0.002 | 0.350 ± 0.021 | 0.558 ± 0.107 | 0.169 ± 0.053 | 0.038 ± 0.026 | 0.001 ± 0.001 | 0.003 ± 0.001 | 0.003 ± 0.005 | 0.016 ± 0.019 | 0.030 ± 0.025 |
| lof | 0.263 ± 0.009 | 0.317 ± 0.014 | 0.287 ± 0.010 | 0.088 ± 0.004 | 0.215 ± 0.006 | 0.391 ± 0.039 | 0.409 ± 0.032 | 0.278 ± 0.024 | 0.129 ± 0.022 | 0.164 ± 0.017 | 0.339 ± 0.035 | 0.527 ± 0.025 | 0.316 ± 0.041 |
| xgboost | 0.516 ± 0.006 | 0.952 ± 0.002 | 0.669 ± 0.006 | 0.089 ± 0.003 | 0.874 ± 0.001 | 0.996 ± 0.005 | 0.937 ± 0.004 | 0.829 ± 0.008 | 0.877 ± 0.017 | 0.996 ± 0.005 | 1.000 ± 0.000 | 0.997 ± 0.004 | 0.991 ± 0.001 |
| logistic_regression | 0.347 ± 0.003 | 0.817 ± 0.007 | 0.488 ± 0.004 | 0.152 ± 0.001 | 0.457 ± 0.005 | 0.922 ± 0.005 | 0.913 ± 0.017 | 0.807 ± 0.019 | 0.877 ± 0.013 | 0.998 ± 0.002 | 0.001 ± 0.002 | 0.996 ± 0.002 | 0.988 ± 0.002 |

## Model families: Test 1, grid_frequency_100ms

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | 0.128 ± 0.015 | 0.942 ± 0.023 | 0.224 ± 0.023 | 0.665 ± 0.085 | 0.393 ± 0.016 | 1.000 ± 0.000 | 0.997 ± 0.004 | 1.000 ± 0.000 | 0.990 ± 0.007 | 0.999 ± 0.002 | 0.554 ± 0.178 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| lof | 0.083 ± 0.006 | 0.559 ± 0.022 | 0.145 ± 0.010 | 0.629 ± 0.035 | 0.201 ± 0.027 | 0.982 ± 0.017 | 0.524 ± 0.145 | 0.241 ± 0.032 | 0.637 ± 0.067 | 0.393 ± 0.075 | 0.998 ± 0.004 | 0.515 ± 0.225 | 0.219 ± 0.071 |
| xgboost | 0.716 ± 0.015 | 0.947 ± 0.008 | 0.815 ± 0.008 | 0.038 ± 0.002 | 0.953 ± 0.005 | 0.989 ± 0.005 | 0.904 ± 0.025 | 0.755 ± 0.033 | 0.964 ± 0.030 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.004 | 1.000 ± 0.000 |
| logistic_regression | 0.395 ± 0.023 | 0.805 ± 0.009 | 0.530 ± 0.022 | 0.125 ± 0.006 | 0.701 ± 0.015 | 0.853 ± 0.023 | 0.621 ± 0.040 | 0.987 ± 0.017 | 0.997 ± 0.005 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

## Model families: Test 3, generator

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | 0.426 ± 0.058 | 0.888 ± 0.036 | 0.573 ± 0.049 | 0.125 ± 0.031 | 0.815 ± 0.032 | 0.923 ± 0.031 | 0.998 ± 0.005 | 0.965 ± 0.022 | 0.992 ± 0.012 | 0.963 ± 0.038 | 0.518 ± 0.171 | 0.790 ± 0.089 | 1.000 ± 0.000 |
| lof | 0.289 ± 0.029 | 0.228 ± 0.024 | 0.254 ± 0.021 | 0.057 ± 0.008 | 0.246 ± 0.020 | 0.572 ± 0.140 | 0.150 ± 0.024 | 0.081 ± 0.022 | 0.022 ± 0.009 | 0.044 ± 0.016 | 0.028 ± 0.012 | 0.143 ± 0.036 | 0.798 ± 0.108 |
| xgboost | 0.977 ± 0.004 | 0.984 ± 0.000 | 0.981 ± 0.002 | 0.002 ± 0.000 | 0.997 ± 0.001 | 0.883 ± 0.012 | 1.000 ± 0.000 | 0.983 ± 0.017 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.996 ± 0.006 | 1.000 ± 0.000 |
| logistic_regression | 0.096 ± 0.010 | 0.284 ± 0.037 | 0.143 ± 0.016 | 0.270 ± 0.006 | 0.190 ± 0.002 | 1.000 ± 0.000 | 0.176 ± 0.024 | 0.030 ± 0.032 | 0.049 ± 0.072 | 0.036 ± 0.034 | 0.008 ± 0.008 | 0.038 ± 0.033 | 0.934 ± 0.098 |

## Test 2, Model vs rules, all sensor types

| | precision | recall | f1 | false_alarms | recall_out_of_range | recall_spoofed | recall_stuck |
|---|---|---|---|---|---|---|---|
| short-window / model | 0.981 ± 0.010 | 0.829 ± 0.014 | 0.899 ± 0.009 | 0.002 ± 0.001 | 0.868 ± 0.020 | 0.997 ± 0.006 | 0.703 ± 0.008 |
| short-window / rules | 0.658 ± 0.043 | 0.693 ± 0.034 | 0.675 ± 0.037 | 0.038 ± 0.003 | 1.000 ± 0.000 | 0.091 ± 0.030 | 0.907 ± 0.015 |
| short-window / rules + model | 0.726 ± 0.032 | 0.964 ± 0.010 | 0.828 ± 0.018 | 0.038 ± 0.004 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.919 ± 0.025 |
| Intel-only (section 4) / model | 0.071 ± 0.004 | 0.640 ± 0.026 | 0.127 ± 0.007 | 0.882 ± 0.003 | 0.780 ± 0.062 | 0.742 ± 0.054 | 0.469 ± 0.030 |
| Intel-only (section 4) / rules | 0.658 ± 0.043 | 0.693 ± 0.034 | 0.675 ± 0.037 | 0.038 ± 0.003 | 1.000 ± 0.000 | 0.091 ± 0.030 | 0.907 ± 0.015 |
| Intel-only (section 4) / rules + model | 0.097 ± 0.007 | 0.923 ± 0.011 | 0.176 ± 0.012 | 0.897 ± 0.002 | 1.000 ± 0.000 | 0.806 ± 0.036 | 0.951 ± 0.017 |

## Test 2, Model by sensor type

| | positive_share | precision | recall | f1 | false_alarms | pr_auc |
|---|---|---|---|---|---|---|
| short-window / all | 0.095 ± 0.006 | 0.981 ± 0.010 | 0.829 ± 0.014 | 0.899 ± 0.009 | 0.002 ± 0.001 | 0.947 ± 0.002 |
| short-window / water_level | 0.095 ± 0.010 | 0.948 ± 0.022 | 0.849 ± 0.027 | 0.895 ± 0.007 | 0.005 ± 0.002 | 0.922 ± 0.014 |
| short-window / rainfall | 0.083 ± 0.016 | 0.981 ± 0.019 | 0.778 ± 0.034 | 0.868 ± 0.027 | 0.001 ± 0.001 | 0.948 ± 0.019 |
| short-window / temperature | 0.092 ± 0.009 | 1.000 ± 0.000 | 0.840 ± 0.063 | 0.912 ± 0.037 | 0.000 ± 0.000 | 0.966 ± 0.003 |
| short-window / traffic_flow | 0.109 ± 0.003 | 0.996 ± 0.007 | 0.837 ± 0.005 | 0.910 ± 0.004 | 0.000 ± 0.001 | 0.972 ± 0.010 |
| Intel-only (section 4) / all | 0.095 ± 0.006 | 0.071 ± 0.004 | 0.640 ± 0.026 | 0.127 ± 0.007 | 0.882 ± 0.003 | 0.108 ± 0.009 |
| Intel-only (section 4) / water_level | 0.095 ± 0.010 | 0.058 ± 0.012 | 0.366 ± 0.043 | 0.101 ± 0.018 | 0.620 ± 0.014 | 0.072 ± 0.010 |
| Intel-only (section 4) / rainfall | 0.083 ± 0.016 | 0.062 ± 0.004 | 0.714 ± 0.093 | 0.113 ± 0.005 | 0.972 ± 0.004 | 0.105 ± 0.038 |
| Intel-only (section 4) / temperature | 0.092 ± 0.009 | 0.073 ± 0.010 | 0.737 ± 0.031 | 0.132 ± 0.017 | 0.958 ± 0.007 | 0.125 ± 0.029 |
| Intel-only (section 4) / traffic_flow | 0.109 ± 0.003 | 0.085 ± 0.005 | 0.746 ± 0.052 | 0.153 ± 0.010 | 0.980 ± 0.007 | 0.130 ± 0.024 |

## Test 2, Share flagged among windows without a value fault

| | model | rules |
|---|---|---|
| short-window / clean | 0.002 ± 0.001 | 0.037 ± 0.003 |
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
| short-window / 0.1 | 0.865 ± 0.011 | 0.897 ± 0.005 | 0.880 ± 0.005 | 0.015 ± 0.001 |
| short-window / 0.2 | 0.916 ± 0.008 | 0.886 ± 0.009 | 0.901 ± 0.003 | 0.008 ± 0.001 |
| short-window / 0.3 | 0.935 ± 0.007 | 0.883 ± 0.009 | 0.908 ± 0.006 | 0.006 ± 0.000 |
| short-window / 0.4 | 0.954 ± 0.012 | 0.877 ± 0.009 | 0.914 ± 0.008 | 0.004 ± 0.001 |
| short-window / 0.5 | 0.968 ± 0.014 | 0.874 ± 0.009 | 0.919 ± 0.007 | 0.003 ± 0.001 |
| short-window / 0.6 | 0.972 ± 0.011 | 0.868 ± 0.010 | 0.917 ± 0.008 | 0.003 ± 0.001 |
| short-window / 0.7 | 0.978 ± 0.008 | 0.854 ± 0.006 | 0.912 ± 0.005 | 0.002 ± 0.001 |
| short-window / 0.8 | 0.982 ± 0.008 | 0.827 ± 0.010 | 0.898 ± 0.006 | 0.002 ± 0.001 |
| short-window / 0.9 | 0.992 ± 0.000 | 0.762 ± 0.010 | 0.862 ± 0.006 | 0.001 ± 0.000 |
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

## 4. Improvements

Each change was chosen on validation windows only (each source's last training windows,
after the gap); test windows only report. Every cell is the mean ± sd over injection
seeds 0-2, on the cached tables of section 8 (`experiment`, `score_variant`). The output
of each run is pasted at the end of this section.

### 4.1 Does the generator help?

The model trained without the generator, against the model with all 50 runs, on the
grid sources' validation windows: grid 1 s 0.788 to 0.804, grid 100 ms 0.964 to 0.965,
mean +0.009. The rule set before the run (drop it at +0.01 or more, keep all of it at
-0.01 or less, else keep a smaller share) gives **10 runs**, so training is faster and
the generator still covers sensors with ranges and locations. With 10 runs the 1 s test
PR-AUC is 0.817 (0.801 with 50).

### 4.2 Generalization: features that describe the fault, not the source

Two stages (and a third when both of stage B's kinds help), each kept by the rule: the
mean unseen-source PR-AUC must rise, and no real source's in-source validation PR-AUC
may drop by more than 0.02. The generator does not count in that margin: it is
synthetic and its runs are near-repeats (decided 2026-10-26, after a first run in which
it did count and the winner was base without the source columns + shape + `fft`).

| variant | in-source: generator / 1 s / 100 ms | unseen: generator / 1 s / 100 ms / **mean** |
|---|---|---|
| base (the saved model's features) | 0.996 / 0.809 / 0.964 | 0.097 / 0.193 / 0.191 / **0.161** |
| A: base without the source columns | 0.991 / 0.819 / 0.951 | 0.159 / 0.155 / 0.360 / 0.224 |
| A: z-score | 0.821 / 0.862 / 0.947 | 0.190 / 0.726 / 0.339 / 0.418 |
| **A: robust z (stage A winner)** | 0.839 / 0.881 / 0.949 | 0.192 / 0.770 / 0.420 / **0.461** |
| B: robust z + shape | 0.880 / 0.893 / 0.986 | 0.196 / 0.792 / 0.677 / 0.555 |
| B: robust z + `fft` | 0.871 / 0.899 / 0.971 | 0.218 / 0.797 / 0.514 / 0.510 |
| B: robust z + `haar` | 0.859 / 0.887 / 0.973 | 0.194 / 0.798 / 0.593 / 0.528 |
| B: robust z + `ssa` | 0.873 / 0.904 / 0.975 | 0.224 / 0.782 / 0.568 / 0.525 |
| B: robust z + `db4` | 0.853 / 0.886 / 0.971 | 0.201 / 0.778 / 0.418 / 0.466 |
| **C: robust z + shape + `haar` (winner)** | 0.887 / **0.890** / **0.988** | 0.198 / 0.786 / **0.739** / **0.574** |
| first run's winner: no source columns + shape + `fft` | 0.992 / 0.858 / 0.990 | 0.134 / 0.844 / 0.569 / 0.516 |
| first run, extra row: robust z + shape + `fft` | 0.891 / 0.894 / 0.987 | 0.223 / 0.789 / 0.713 / 0.575 |

- **Robust z:** every window scaled by its own median and median absolute deviation,
  the same for every source (no range scaling for the model's value columns; ranges
  stay in `PreProcess` for the static checks). It drops the columns that name the
  source (`sample_count`, `has_range`, `mean`, the spatial columns).
- **Shape features**, per reading, the same at any scale (not at any rate: they are
  counted in readings): the largest step and level in the window's own robust spread,
  the share of sign flips of the steps, the lag-1 correlation of the steps, the
  spectral peak's share of the power, the steps' kurtosis, rolling-variance max over
  median.
- **Decoupling at the sensor's own rate:** the series resampled on its median step
  (today `PreProcess.resample` puts it on a 1 s grid, which keeps 21 of a 100 ms
  window's 200 readings), then each method; `haar` and `db4` as shares of their total
  energy. On robust z every method helps; `haar` most with shape features, `fft` and
  `ssa` close behind (robust z + shape + `fft` scored 0.575 in the first run, the same
  within the noise). On Intel Lab (#9) no method helped, but those windows held 20
  readings over 10 minutes. The bands are fractions of each sensor's own rate, so these
  columns are free of scale, not of rate.
- **Against the first run's winner,** the new one generalizes better on 100 ms and the
  generator (unseen 0.739 and 0.198 against 0.569 and 0.134) and scores higher in-source
  on 1 s (0.890 against 0.858), but lower on 1 s unseen (0.786 against 0.844) and on
  the generator's own in-source score (0.887 against 0.992).
- These columns are research only: the saved model keeps `PreProcess`'s features, so
  `AnomalyDetector` can load it. The winner's numbers are on validation windows; its
  test numbers come with the move into `PreProcess` (section 6).

### 4.3 XGBoost settings

12 settings (100/300 trees, depth 4/6/8, learning rate 0.1/0.3), in-source validation
PR-AUC on the base features. XGBoost's defaults (100 trees, depth 6, rate 0.3: 0.923)
are within 0.005 of the best (300 trees, depth 8, rate 0.1: 0.924) at a quarter of its
size, so they stay (`SHORT_PARAMS = {}`).

### 4.4 A threshold per sampling rate

`BaselineModel` stores a threshold per rate (readings per second) and the window length;
`AnomalyDetector` judges each sensor at the threshold of the rate nearest its window's
readings per second (on a log scale), and at the single threshold when no rate applies.
Models saved before keep loading with their single threshold. The rates' thresholds come
from the real grid sources' validation windows only. In test 3 the generator, at the
1 reading/s threshold, keeps 0.0 % false alarms and 91 % recall (98 % at its own,
undeployable threshold).

### 4.5 Readings that share a timestamp

`PreProcess.sensor_series` sorted a sensor's readings by time, then by value; it now
breaks ties by `packet_order` (the sending order), which is right for any source; no
reading is moved in time, and nothing changes where timestamps differ (the grid sources
and the generator have no ties, so section 3's model is unaffected).

**Intel Lab changes.** The notebook puts Intel Lab on a 31 s slot grid, and two
readings of one sensor often fall into one slot, so they share a window timestamp:
390,366 such pairs, in 252,621 of 582,795 sensor-windows. Ordered by `packet_order`
(their real order) instead of by value, the features of 84,386 sensor-windows (14.5 %)
change: the level and spread do not (`mean`, `variance`), but the order-dependent ones
do, by up to 0.67 (`flatline_ratio`), 2.41 (`rate_of_change_max_abs`,
`spatial_delta_last`), 0.80 (`rate_of_change_mean_abs`) and 0.46
(`rolling_variance_max`), in range units. The section 4 model and the earlier Intel Lab
results (sections 2-7 of the notebook) were made with the value order; re-running
them belongs to the step that moves the new features into `PreProcess` (section 6),
which retrains section 4 anyway. Measured once on all Intel Lab windows (old and new
order side by side, outside the notebook). On the 100 ms windows with whole-second
timestamps it alone lifts PR-AUC from 0.569 to 0.683 and cuts false alarms from 34 %
to 4.3 % (same tables, before the generator share changed; 0.696 and 5.3 % in
section 3, with 10 generator runs).

### 4.6 Latency

The latency window's 42 sensors now have locations, so the k-nearest search runs
(5 neighbours each): 103 ms (p50) and 106 ms (p99), under the 1 s budget, so nothing was
optimized. One profiled run of section 3 (`deduplicate` 43 %, `find_range` 21 %: for a
sensor without a range it scans its whole cluster; `sensor_series` 12 %):

```
         252699 function calls (252698 primitive calls) in 0.174 seconds
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.012    0.012    0.172    0.172 src\guardian_layer\ai\datasets\windows.py:60(process_window)
        1    0.042    0.042    0.074    0.074 src\guardian_layer\pipelines\preprocess.py:110(deduplicate)
       42    0.037    0.001    0.037    0.001 src\guardian_layer\pipelines\preprocess.py:201(find_range)
       42    0.002    0.000    0.021    0.000 src\guardian_layer\pipelines\preprocess.py:193(sensor_series)
```

### 4.7 Output of the experiments

Pasted verbatim, except the first generalization run's headings, renamed to tell the
two runs apart.

```
## Generator experiment
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean |
|---|---|---|---|---|
| all sources | 0.999 ± 0.001 | 0.788 ± 0.018 | 0.964 ± 0.005 | 0.917 ± 0.008 |
| without the generator |  | 0.804 ± 0.008 | 0.965 ± 0.007 | 0.884 ± 0.003 |
grid validation PR-AUC without the generator: +0.0088 -> keep 10 runs

## Generalization, stage A: normalization
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean | unseen_pr_auc_generator | unseen_pr_auc_grid_frequency | unseen_pr_auc_grid_frequency_100ms | unseen_mean |
|---|---|---|---|---|---|---|---|---|
| base | 0.996 ± 0.001 | 0.809 ± 0.009 | 0.964 ± 0.005 | 0.923 ± 0.003 | 0.097 ± 0.005 | 0.193 ± 0.025 | 0.191 ± 0.029 | 0.161 ± 0.015 |
| base, no source columns | 0.991 ± 0.003 | 0.819 ± 0.002 | 0.951 ± 0.003 | 0.920 ± 0.001 | 0.159 ± 0.004 | 0.155 ± 0.008 | 0.360 ± 0.043 | 0.224 ± 0.011 |
| z-score | 0.821 ± 0.006 | 0.862 ± 0.003 | 0.947 ± 0.006 | 0.877 ± 0.004 | 0.190 ± 0.013 | 0.726 ± 0.034 | 0.339 ± 0.073 | 0.418 ± 0.020 |
| robust z | 0.839 ± 0.011 | 0.881 ± 0.002 | 0.949 ± 0.007 | 0.890 ± 0.005 | 0.192 ± 0.008 | 0.770 ± 0.019 | 0.420 ± 0.025 | 0.461 ± 0.005 |

## Generalization, stage B: shape and decoupling
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean | unseen_pr_auc_generator | unseen_pr_auc_grid_frequency | unseen_pr_auc_grid_frequency_100ms | unseen_mean |
|---|---|---|---|---|---|---|---|---|
| robust z | 0.839 ± 0.011 | 0.881 ± 0.002 | 0.949 ± 0.007 | 0.890 ± 0.005 | 0.192 ± 0.008 | 0.770 ± 0.019 | 0.420 ± 0.025 | 0.461 ± 0.005 |
| robust z + shape | 0.880 ± 0.007 | 0.893 ± 0.005 | 0.986 ± 0.001 | 0.920 ± 0.002 | 0.196 ± 0.024 | 0.792 ± 0.004 | 0.677 ± 0.086 | 0.555 ± 0.021 |
| robust z + fft | 0.871 ± 0.005 | 0.899 ± 0.001 | 0.971 ± 0.005 | 0.913 ± 0.003 | 0.218 ± 0.004 | 0.797 ± 0.029 | 0.514 ± 0.057 | 0.510 ± 0.016 |
| robust z + haar | 0.859 ± 0.008 | 0.887 ± 0.003 | 0.973 ± 0.002 | 0.906 ± 0.004 | 0.194 ± 0.010 | 0.798 ± 0.015 | 0.593 ± 0.063 | 0.528 ± 0.019 |
| robust z + db4 | 0.853 ± 0.013 | 0.886 ± 0.001 | 0.971 ± 0.002 | 0.903 ± 0.004 | 0.201 ± 0.010 | 0.778 ± 0.018 | 0.418 ± 0.072 | 0.466 ± 0.028 |
| robust z + ssa | 0.873 ± 0.008 | 0.904 ± 0.003 | 0.975 ± 0.004 | 0.917 ± 0.003 | 0.224 ± 0.021 | 0.782 ± 0.011 | 0.568 ± 0.088 | 0.525 ± 0.038 |

## Generalization, stage C: together
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean | unseen_pr_auc_generator | unseen_pr_auc_grid_frequency | unseen_pr_auc_grid_frequency_100ms | unseen_mean |
|---|---|---|---|---|---|---|---|---|
| robust z | 0.839 ± 0.011 | 0.881 ± 0.002 | 0.949 ± 0.007 | 0.890 ± 0.005 | 0.192 ± 0.008 | 0.770 ± 0.019 | 0.420 ± 0.025 | 0.461 ± 0.005 |
| robust z + shape + haar | 0.887 ± 0.009 | 0.890 ± 0.007 | 0.988 ± 0.000 | 0.921 ± 0.004 | 0.198 ± 0.003 | 0.786 ± 0.013 | 0.739 ± 0.021 | 0.574 ± 0.011 |
stage A: robust z; stage B: shape kept True, decoupling robust z + haar
winner: robust z + shape + haar

## First run (the generator counted in the margin), stage A: normalization
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean | unseen_pr_auc_generator | unseen_pr_auc_grid_frequency | unseen_pr_auc_grid_frequency_100ms | unseen_mean |
|---|---|---|---|---|---|---|---|---|
| base | 0.996 ± 0.001 | 0.809 ± 0.009 | 0.964 ± 0.005 | 0.923 ± 0.003 | 0.097 ± 0.005 | 0.193 ± 0.025 | 0.191 ± 0.029 | 0.161 ± 0.015 |
| base, no source columns | 0.991 ± 0.003 | 0.819 ± 0.002 | 0.951 ± 0.003 | 0.920 ± 0.001 | 0.159 ± 0.004 | 0.155 ± 0.008 | 0.360 ± 0.043 | 0.224 ± 0.011 |
| z-score | 0.821 ± 0.006 | 0.862 ± 0.003 | 0.947 ± 0.006 | 0.877 ± 0.004 | 0.190 ± 0.013 | 0.726 ± 0.034 | 0.339 ± 0.073 | 0.418 ± 0.020 |
| robust z | 0.839 ± 0.011 | 0.881 ± 0.002 | 0.949 ± 0.007 | 0.890 ± 0.005 | 0.192 ± 0.008 | 0.770 ± 0.019 | 0.420 ± 0.025 | 0.461 ± 0.005 |
## First run, stage B: shape and decoupling
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean | unseen_pr_auc_generator | unseen_pr_auc_grid_frequency | unseen_pr_auc_grid_frequency_100ms | unseen_mean |
|---|---|---|---|---|---|---|---|---|
| base, no source columns | 0.991 ± 0.003 | 0.819 ± 0.002 | 0.951 ± 0.003 | 0.920 ± 0.001 | 0.159 ± 0.004 | 0.155 ± 0.008 | 0.360 ± 0.043 | 0.224 ± 0.011 |
| base, no source columns + shape | 0.993 ± 0.002 | 0.848 ± 0.004 | 0.988 ± 0.001 | 0.943 ± 0.002 | 0.122 ± 0.017 | 0.780 ± 0.025 | 0.538 ± 0.092 | 0.480 ± 0.037 |
| base, no source columns + fft | 0.992 ± 0.002 | 0.811 ± 0.003 | 0.973 ± 0.003 | 0.925 ± 0.002 | 0.099 ± 0.015 | 0.636 ± 0.059 | 0.491 ± 0.061 | 0.408 ± 0.031 |
| base, no source columns + haar | 0.992 ± 0.003 | 0.817 ± 0.004 | 0.975 ± 0.001 | 0.928 ± 0.001 | 0.096 ± 0.034 | 0.554 ± 0.064 | 0.271 ± 0.027 | 0.307 ± 0.040 |
| base, no source columns + db4 | 0.991 ± 0.003 | 0.805 ± 0.003 | 0.975 ± 0.002 | 0.924 ± 0.001 | 0.085 ± 0.014 | 0.425 ± 0.073 | 0.278 ± 0.121 | 0.262 ± 0.037 |
| base, no source columns + ssa | 0.991 ± 0.004 | 0.873 ± 0.007 | 0.977 ± 0.004 | 0.947 ± 0.003 | 0.138 ± 0.016 | 0.718 ± 0.043 | 0.250 ± 0.097 | 0.369 ± 0.041 |
## First run, stage C: together
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean | unseen_pr_auc_generator | unseen_pr_auc_grid_frequency | unseen_pr_auc_grid_frequency_100ms | unseen_mean |
|---|---|---|---|---|---|---|---|---|
| base, no source columns | 0.991 ± 0.003 | 0.819 ± 0.002 | 0.951 ± 0.003 | 0.920 ± 0.001 | 0.159 ± 0.004 | 0.155 ± 0.008 | 0.360 ± 0.043 | 0.224 ± 0.011 |
| base, no source columns + shape + fft | 0.992 ± 0.002 | 0.858 ± 0.004 | 0.990 ± 0.001 | 0.947 ± 0.002 | 0.134 ± 0.011 | 0.844 ± 0.015 | 0.569 ± 0.020 | 0.516 ± 0.005 |
stage A: base, no source columns; stage B: shape kept True, decoupling base, no source columns + fft
winner: base, no source columns + shape + fft

## First run, extra row: robust z with shape and fft
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean | unseen_pr_auc_generator | unseen_pr_auc_grid_frequency | unseen_pr_auc_grid_frequency_100ms | unseen_mean |
|---|---|---|---|---|---|---|---|---|
| robust z + shape + fft | 0.891 ± 0.007 | 0.894 ± 0.007 | 0.987 ± 0.004 | 0.924 ± 0.001 | 0.223 ± 0.025 | 0.789 ± 0.007 | 0.713 ± 0.083 | 0.575 ± 0.018 |

## Tuning
| | val_pr_auc_generator | val_pr_auc_grid_frequency | val_pr_auc_grid_frequency_100ms | val_mean |
|---|---|---|---|---|
| 100 trees, depth 4, rate 0.1 | 0.991 ± 0.002 | 0.700 ± 0.003 | 0.949 ± 0.007 | 0.880 ± 0.002 |
| 100 trees, depth 4, rate 0.3 | 0.995 ± 0.002 | 0.750 ± 0.022 | 0.963 ± 0.006 | 0.903 ± 0.008 |
| 100 trees, depth 6, rate 0.1 | 0.995 ± 0.001 | 0.781 ± 0.010 | 0.958 ± 0.006 | 0.911 ± 0.004 |
| 100 trees, depth 6, rate 0.3 | 0.996 ± 0.001 | 0.809 ± 0.009 | 0.964 ± 0.005 | 0.923 ± 0.003 |
| 100 trees, depth 8, rate 0.1 | 0.995 ± 0.001 | 0.807 ± 0.009 | 0.962 ± 0.005 | 0.921 ± 0.003 |
| 100 trees, depth 8, rate 0.3 | 0.996 ± 0.000 | 0.808 ± 0.003 | 0.963 ± 0.004 | 0.923 ± 0.000 |
| 300 trees, depth 4, rate 0.1 | 0.995 ± 0.001 | 0.747 ± 0.004 | 0.963 ± 0.006 | 0.902 ± 0.001 |
| 300 trees, depth 4, rate 0.3 | 0.996 ± 0.001 | 0.798 ± 0.005 | 0.965 ± 0.004 | 0.920 ± 0.002 |
| 300 trees, depth 6, rate 0.1 | 0.996 ± 0.001 | 0.803 ± 0.011 | 0.964 ± 0.005 | 0.921 ± 0.003 |
| 300 trees, depth 6, rate 0.3 | 0.996 ± 0.001 | 0.800 ± 0.004 | 0.964 ± 0.004 | 0.920 ± 0.001 |
| 300 trees, depth 8, rate 0.1 | 0.996 ± 0.001 | 0.813 ± 0.003 | 0.964 ± 0.004 | 0.924 ± 0.001 |
| 300 trees, depth 8, rate 0.3 | 0.996 ± 0.000 | 0.791 ± 0.002 | 0.963 ± 0.005 | 0.917 ± 0.001 |
pick: 100 trees, depth 6, rate 0.3 -> SHORT_PARAMS = {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.3}
```

## 5. Caveats

- **The sources score differently with today's features.** Grid windows are z-scored
  inside each window (grid frequency has no range), generator windows are scaled by
  their range, and `has_range`, `sample_count`, `mean` and the spatial columns tell the
  sources apart. Section 4.2 shows that removing them and adding shape features is what
  generalizes; until those reach `PreProcess`, the saved model learns per source.
- **The generator test is not independent.** The generator trains (10 runs), and every
  run follows the same per-type waves, so tests 2 and 3 say little about new sensors;
  the unseen-source rows are the honest ones.
- **Packet counters never train.** Every training window is free of packet problems, so
  `duplicate_count` and the other counters are always 0 there.
- **The spoof check cannot run on grid** (no ranges, no locations). On the generator it
  runs on every window and never fires: the injected spoofs (3-6 normal spreads) stay
  far below its fixed 0.2 range-delta.
- **The 100 ms data is four stations** recorded in 2019; with about 5,160 validation
  windows a seed, its threshold varies between seeds (0.79-0.94).
- **Whole-second timestamps** (as the Twin sends them) are reported for information
  only: the Twin's timestamps were raised on #13, where the decision was not to
  optimise the model for the Twin's window.
- **#66 noise cleaning** would smooth exactly the `noise`, `spike` and `oscillation`
  faults this model is for; the per-kind recall here is the baseline #66's filters are
  compared against.

## 6. What next

1. **Move section 4.2's winner into `PreProcess`** (robust z scaling for the model's
   value columns, shape features, `haar` at the sensor's own rate), retrain this model
   and the notebook's section 4 model, and report both on their test windows; re-run
   the Intel Lab sections too, whose features the tie order changed (section 4.5). It
   changes `feature_keys()`, so it is asked on the issue first.
2. **Then re-run the generator experiment** (section 4.1): with source-free features
   the generator may add nothing to training, and the lead's direction on #13 is to
   train on real data.
3. On 1 s data, look for what separates noise and oscillation from normal 1 s
   variation (the winner lifts 1 s in-source PR-AUC from 0.809 to 0.890).
4. A 60 s window (the lead allows 20-60 s) needs the live buffer changed first.
5. #66: test the noise filters against these per-kind recalls and false alarms.
