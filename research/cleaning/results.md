# Noise cleaning: does a filter help the short-window model? (#66)

## 1. Question

#66 asked for a noise-cleaning step in preprocessing, so that noise is removed before
the features "without removing the signals the model has to detect". After #13 split
anomaly detection into a short- and a long-window model (#96), it was agreed on #66 to
test two or three filters against the short-window model, comparing false alarms and
the recall of each fault kind, and to keep a cleaning step only if false alarms drop
and no kind's recall does; otherwise to close #66 with the numbers. This is that test
(section 10 of `research/research.ipynb`).

**Short answer.**

- **No filter passes; no cleaning step is added.** All three (moving median, EMA
  low-pass, Kalman) fail the keep rule on both grid sources.
- **On 1 s data every filter raises false alarms:** 0.004 without a filter, 0.006-0.007
  with one.
- **On 100 ms data false alarms fall (0.009 to 0.004-0.005), but the faults go with
  them:** stuck values from 91 % caught to 55-66 %, noise from 82 % to 71-73 %, and the
  median filter erases spikes (92 % to 2 %).
- **The model ranks windows worse with every filter:** held-out PR-AUC falls from 0.918
  to 0.80-0.85 (1 s) and from 0.984 to 0.87-0.97 (100 ms).
- **1 s noise recall, the model's weakest kind, does not really improve.** At each
  filter's own threshold it rises (0.073 to 0.10-0.18), but those thresholds also flag
  more clean windows. At the baseline's false-alarm rate EMA and Kalman catch the same
  noise as no filter (0.065, 0.075 vs 0.073); only the median keeps a gain (0.123),
  while its spike recall falls from 0.928 to 0.184.
- **Why:** the 1 s false alarms do look like noise (fast-alternating steps), but a
  filter smooths injected noise and healthy jitter alike, and it also makes every
  healthy window smoother, so a stuck (flat) value stands out less. On 100 ms data the
  false alarms look like bursts and spikes, not noise, so there is no noise to remove.
- **Recommendation:** keep the short-window features on the raw series and close #66.

## 2. Setup

- **Model and data:** section 8's short-window model and data, unchanged: XGBoost on
  `SHORT_MODEL_KEYS` (packet counters, robust z value features, shape features, `haar`
  at the sensor's own rate), trained on `grid_frequency` (1 s), `grid_frequency_100ms`
  and 10 generator runs, 20 s windows, the short-window kinds injected (injection seeds
  0-2), the same time split, gaps and validation windows as
  `research/short_window/results.md` section 2.
- **Filters** (one setting each), run on each sensor's raw series before the
  short-window columns are computed; the packet counters and section 4's base columns
  stay on the raw readings:

  | name | what it does | setting |
  |---|---|---|
  | `none` | no filter (the baseline, rebuilt by the same code) | |
  | `median` | centred moving median | 5 readings |
  | `ema` | exponential moving average, forward in time (a first-order low-pass) | alpha 0.3 |
  | `kalman` | 1-D local-level Kalman filter | measurement std from the window: median(\|step\|) / (0.6745 × √2); process variance 0.1 × measurement variance |

  A series shorter than 4 readings (`preprocess.min_samples`), shorter than the
  median's 5, flat, or with a zero noise estimate is left as it is.
- **Fair comparison:** for each filter and seed the model is retrained and its
  thresholds re-picked on its own validation windows exactly as section 8 does; every
  filter is scored on the same test windows.
- **Scored at the threshold of the source's rate** (what `AnomalyDetector` applies
  live): tests 1 (each grid source's held-out windows) and 3 (generator runs 0-2). The
  unseen-source rows keep section 8's thresholds: the source's own one for "seen", the
  pooled one of the other sources for "unseen".
- **Also at the baseline's false-alarm rate** (reported, not gated): each filter's
  test 1 again, at the threshold that flags the same share of clean test windows as
  `none` does in that seed (`... at the baseline's false alarms` tables). Picked on
  the test windows themselves, so it is a comparison at one operating point, not a
  threshold the detector could use.
- **Keep rule** (fixed before the run): on both grid sources' test 1, mean over the 3
  seeds,
  - false alarms below `none`'s mean minus max(`none`'s seed sd, 0.001), and
  - for each of `stuck`, `spike`, `noise`, `oscillation`, `sine`, `ramp`, `pattern`,
    `uniform`, recall at least `none`'s mean minus max(`none`'s seed sd, 0.01).

  "Does not drop" is read as "not lower beyond seed noise" (sample sd over the seeds).
  The floors stop a single window from deciding: several kinds score 1.000 ± 0.000, and
  1 s false alarms are 0.004 ± 0.000. The generator and the unseen sources are
  reported, not gated: the generator's noise (1 % of the range) is far above real
  sensors', and the model is judged on real data.
- **What is at stake:** without a filter, 1 s noise recall is already 0.073 ± 0.023
  (the model cannot tell injected noise from normal 1 s variation at the live
  threshold), so on 1 s the noise check only protects recall down to 0.050; the 100 ms
  noise recall (0.820 ± 0.033) is the check that bites.
- **False alarms of the baseline:** on the `none` model, the clean test windows it
  flags against those it does not, and the injected noise windows, described by the
  median of five columns that measure a window's noise texture: the share of the
  finest-scale `haar` energy (`n_haar_d1_energy`), how often the steps change sign
  (`sign_flip_share`), the correlation of each step with the next (`diff_autocorr`),
  the largest rolling variance over the median one (`rolling_variance_ratio`) and the
  largest step in the window's own robust spread (`max_abs_step`). They are all
  scale-free, so the profile compares texture, not raw amplitude.
- **Reproduce:** run section 10 of `research/research.ipynb` (`clean_main()`; needs
  section 8's cells). The tables of each filter and seed are built once (about 5-22
  minutes each on a 16-CPU Windows machine, Python 3.12.12, XGBoost 3.4.1) and cached
  in `~/.cache/guardian_layer/short_tables/`; with the cache the output below takes
  about 65 s. No model is saved.

## 3. Results

Output of `clean_main()`, pasted verbatim.

```
settings: {"filters": ["none", "median", "ema", "kalman"], "clean_window": 5, "ema_alpha": 0.3, "kalman_process_ratio": 0.1, "injection_seeds": [0, 1, 2], "recall_floor": 0.01, "false_alarm_floor": 0.001, "seconds": 403}
filter latency, 42 sensors x 200 readings: {"none": {"p50_ms": 0.028049995307810605, "p99_ms": 0.03608099796110764}, "median": {"p50_ms": 8.924049994675443, "p99_ms": 11.248838003230047}, "ema": {"p50_ms": 6.196200003614649, "p99_ms": 9.585887997673124}, "kalman": {"p50_ms": 6.822450006438885, "p99_ms": 15.026306998042855}}
median: keeps=False
ema: keeps=False
kalman: keeps=False
picked: none

## Test 1, grid_frequency

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.948 ± 0.003 | 0.770 ± 0.014 | 0.850 ± 0.008 | 0.004 ± 0.000 | 0.918 ± 0.004 | 0.853 ± 0.012 | 0.928 ± 0.020 | 0.073 ± 0.023 | 0.824 ± 0.016 | 0.998 ± 0.002 | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.477 ± 0.043 | 0.953 ± 0.005 | 0.647 ± 0.015 | 0.770 ± 0.009 | 0.910 ± 0.008 | 0.863 ± 0.015 | 0.886 ± 0.011 |
| median | 0.904 ± 0.009 | 0.619 ± 0.007 | 0.735 ± 0.004 | 0.007 ± 0.001 | 0.803 ± 0.004 | 0.584 ± 0.035 | 0.195 ± 0.006 | 0.177 ± 0.027 | 0.704 ± 0.019 | 0.964 ± 0.003 | 0.999 ± 0.001 | 0.998 ± 0.002 | 0.334 ± 0.031 | 0.762 ± 0.009 | 0.313 ± 0.010 | 0.444 ± 0.012 | 0.805 ± 0.017 | 0.775 ± 0.004 | 0.789 ± 0.006 |
| ema | 0.903 ± 0.015 | 0.683 ± 0.005 | 0.778 ± 0.006 | 0.007 ± 0.001 | 0.854 ± 0.004 | 0.447 ± 0.034 | 0.818 ± 0.021 | 0.116 ± 0.018 | 0.677 ± 0.009 | 0.996 ± 0.001 | 0.999 ± 0.001 | 0.999 ± 0.001 | 0.407 ± 0.029 | 0.822 ± 0.021 | 0.451 ± 0.005 | 0.583 ± 0.009 | 0.865 ± 0.015 | 0.837 ± 0.009 | 0.851 ± 0.008 |
| kalman | 0.916 ± 0.010 | 0.664 ± 0.012 | 0.769 ± 0.009 | 0.006 ± 0.001 | 0.852 ± 0.007 | 0.536 ± 0.018 | 0.756 ± 0.027 | 0.099 ± 0.011 | 0.557 ± 0.013 | 0.996 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.369 ± 0.035 | 0.840 ± 0.021 | 0.421 ± 0.009 | 0.561 ± 0.010 | 0.869 ± 0.005 | 0.826 ± 0.013 | 0.847 ± 0.009 |

## Test 1, grid_frequency_100ms

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.913 ± 0.003 | 0.953 ± 0.007 | 0.933 ± 0.004 | 0.009 ± 0.001 | 0.984 ± 0.003 | 0.911 ± 0.026 | 0.924 ± 0.013 | 0.820 ± 0.033 | 0.989 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.848 ± 0.005 | 0.905 ± 0.014 | 0.875 ± 0.008 | 0.981 ± 0.002 | 1.000 ± 0.000 | 0.990 ± 0.001 |
| median | 0.945 ± 0.016 | 0.789 ± 0.010 | 0.860 ± 0.012 | 0.005 ± 0.002 | 0.870 ± 0.012 | 0.662 ± 0.033 | 0.018 ± 0.012 | 0.714 ± 0.038 | 0.994 ± 0.010 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.992 ± 0.000 | 0.828 ± 0.035 | 0.519 ± 0.039 | 0.638 ± 0.039 | 0.920 ± 0.022 | 0.966 ± 0.004 | 0.942 ± 0.010 |
| ema | 0.955 ± 0.013 | 0.887 ± 0.014 | 0.920 ± 0.002 | 0.004 ± 0.001 | 0.965 ± 0.005 | 0.554 ± 0.062 | 0.852 ± 0.028 | 0.722 ± 0.017 | 0.992 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.005 | 0.908 ± 0.023 | 0.766 ± 0.031 | 0.831 ± 0.009 | 0.981 ± 0.003 | 0.996 ± 0.003 | 0.988 ± 0.003 |
| kalman | 0.946 ± 0.021 | 0.887 ± 0.025 | 0.915 ± 0.005 | 0.005 ± 0.002 | 0.961 ± 0.005 | 0.546 ± 0.070 | 0.848 ± 0.059 | 0.728 ± 0.063 | 0.991 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.005 | 0.882 ± 0.041 | 0.755 ± 0.054 | 0.812 ± 0.018 | 0.973 ± 0.008 | 0.992 ± 0.004 | 0.982 ± 0.003 |

## Test 3, generator

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.844 ± 0.003 | 0.788 ± 0.026 | 0.815 ± 0.013 | 0.015 ± 0.001 | 0.887 ± 0.012 | 0.728 ± 0.044 | 0.803 ± 0.050 | 0.084 ± 0.039 | 0.606 ± 0.079 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.948 ± 0.007 | 0.549 ± 0.020 | 0.695 ± 0.017 | 0.785 ± 0.011 | 1.000 ± 0.000 | 0.880 ± 0.007 |
| median | 0.663 ± 0.041 | 0.718 ± 0.030 | 0.689 ± 0.036 | 0.037 ± 0.005 | 0.781 ± 0.022 | 0.559 ± 0.049 | 0.228 ± 0.031 | 0.154 ± 0.037 | 0.727 ± 0.027 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.992 ± 0.013 | 0.552 ± 0.060 | 0.359 ± 0.032 | 0.435 ± 0.042 | 0.668 ± 0.048 | 0.998 ± 0.003 | 0.799 ± 0.035 |
| ema | 0.762 ± 0.014 | 0.763 ± 0.033 | 0.762 ± 0.019 | 0.024 ± 0.002 | 0.845 ± 0.015 | 0.458 ± 0.033 | 0.755 ± 0.048 | 0.129 ± 0.013 | 0.674 ± 0.050 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.788 ± 0.012 | 0.472 ± 0.020 | 0.590 ± 0.014 | 0.721 ± 0.015 | 1.000 ± 0.000 | 0.838 ± 0.010 |
| kalman | 0.762 ± 0.004 | 0.729 ± 0.042 | 0.745 ± 0.023 | 0.023 ± 0.001 | 0.839 ± 0.024 | 0.544 ± 0.029 | 0.606 ± 0.061 | 0.136 ± 0.053 | 0.480 ± 0.049 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.804 ± 0.009 | 0.411 ± 0.030 | 0.544 ± 0.026 | 0.723 ± 0.006 | 1.000 ± 0.000 | 0.839 ± 0.004 |

## Unseen source

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none / grid_frequency: seen | 0.948 ± 0.003 | 0.770 ± 0.014 | 0.850 ± 0.008 | 0.004 ± 0.000 | 0.918 ± 0.004 | 0.853 ± 0.012 | 0.928 ± 0.020 | 0.073 ± 0.023 | 0.824 ± 0.016 | 0.998 ± 0.002 | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.477 ± 0.043 | 0.953 ± 0.005 | 0.647 ± 0.015 | 0.770 ± 0.009 | 0.910 ± 0.008 | 0.863 ± 0.015 | 0.886 ± 0.011 |
| none / grid_frequency: unseen | 0.387 ± 0.056 | 0.687 ± 0.005 | 0.493 ± 0.044 | 0.110 ± 0.026 | 0.693 ± 0.011 | 0.731 ± 0.047 | 0.787 ± 0.043 | 0.009 ± 0.009 | 0.941 ± 0.016 | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.994 ± 0.001 | 0.020 ± 0.011 | 0.239 ± 0.035 | 0.602 ± 0.018 | 0.340 ± 0.034 | 0.735 ± 0.121 | 0.734 ± 0.011 | 0.731 ± 0.062 |
| none / grid_frequency_100ms: seen | 0.913 ± 0.003 | 0.953 ± 0.007 | 0.933 ± 0.004 | 0.009 ± 0.001 | 0.984 ± 0.003 | 0.911 ± 0.026 | 0.924 ± 0.013 | 0.820 ± 0.033 | 0.989 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.848 ± 0.005 | 0.905 ± 0.014 | 0.875 ± 0.008 | 0.981 ± 0.002 | 1.000 ± 0.000 | 0.990 ± 0.001 |
| none / grid_frequency_100ms: unseen | 0.720 ± 0.071 | 0.565 ± 0.076 | 0.628 ± 0.036 | 0.023 ± 0.009 | 0.733 ± 0.013 | 0.612 ± 0.014 | 0.874 ± 0.039 | 0.004 ± 0.004 | 0.159 ± 0.056 | 1.000 ± 0.000 | 0.713 ± 0.478 | 0.997 ± 0.005 | 0.156 ± 0.082 | 0.485 ± 0.105 | 0.391 ± 0.025 | 0.428 ± 0.030 | 0.963 ± 0.016 | 0.725 ± 0.135 | 0.823 ± 0.097 |
| none / generator: seen | 0.902 ± 0.035 | 0.764 ± 0.022 | 0.827 ± 0.017 | 0.008 ± 0.003 | 0.887 ± 0.012 | 0.719 ± 0.044 | 0.750 ± 0.028 | 0.044 ± 0.023 | 0.517 ± 0.115 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.992 ± 0.013 | 0.988 ± 0.012 | 0.508 ± 0.025 | 0.670 ± 0.020 | 0.857 ± 0.052 | 0.998 ± 0.003 | 0.922 ± 0.028 |
| none / generator: unseen | 0.239 ± 0.013 | 0.667 ± 0.028 | 0.351 ± 0.018 | 0.215 ± 0.005 | 0.201 ± 0.009 | 0.951 ± 0.022 | 0.432 ± 0.097 | 0.281 ± 0.123 | 0.072 ± 0.019 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.983 ± 0.029 | 0.627 ± 0.022 | 0.093 ± 0.006 | 0.373 ± 0.036 | 0.149 ± 0.011 | 0.545 ± 0.032 | 0.892 ± 0.019 | 0.677 ± 0.030 |
| median / grid_frequency: seen | 0.904 ± 0.009 | 0.619 ± 0.007 | 0.735 ± 0.004 | 0.007 ± 0.001 | 0.803 ± 0.004 | 0.584 ± 0.035 | 0.195 ± 0.006 | 0.177 ± 0.027 | 0.704 ± 0.019 | 0.964 ± 0.003 | 0.999 ± 0.001 | 0.998 ± 0.002 | 0.334 ± 0.031 | 0.762 ± 0.009 | 0.313 ± 0.010 | 0.444 ± 0.012 | 0.805 ± 0.017 | 0.775 ± 0.004 | 0.789 ± 0.006 |
| median / grid_frequency: unseen | 0.947 ± 0.008 | 0.466 ± 0.017 | 0.624 ± 0.015 | 0.003 ± 0.000 | 0.709 ± 0.031 | 0.499 ± 0.044 | 0.130 ± 0.008 | 0.021 ± 0.007 | 0.450 ± 0.038 | 0.709 ± 0.085 | 0.998 ± 0.002 | 0.900 ± 0.002 | 0.033 ± 0.003 | 0.595 ± 0.038 | 0.256 ± 0.009 | 0.358 ± 0.006 | 0.947 ± 0.004 | 0.523 ± 0.024 | 0.674 ± 0.021 |
| median / grid_frequency_100ms: seen | 0.945 ± 0.016 | 0.789 ± 0.010 | 0.860 ± 0.012 | 0.005 ± 0.002 | 0.870 ± 0.012 | 0.662 ± 0.033 | 0.018 ± 0.012 | 0.714 ± 0.038 | 0.994 ± 0.010 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.992 ± 0.000 | 0.828 ± 0.035 | 0.519 ± 0.039 | 0.638 ± 0.039 | 0.920 ± 0.022 | 0.966 ± 0.004 | 0.942 ± 0.010 |
| median / grid_frequency_100ms: unseen | 0.631 ± 0.096 | 0.609 ± 0.082 | 0.612 ± 0.008 | 0.039 ± 0.021 | 0.642 ± 0.052 | 0.500 ± 0.066 | 0.050 ± 0.040 | 0.484 ± 0.304 | 0.806 ± 0.059 | 0.946 ± 0.039 | 0.967 ± 0.058 | 0.834 ± 0.275 | 0.351 ± 0.174 | 0.267 ± 0.064 | 0.240 ± 0.063 | 0.253 ± 0.064 | 0.652 ± 0.203 | 0.633 ± 0.157 | 0.611 ± 0.089 |
| median / generator: seen | 0.870 ± 0.019 | 0.632 ± 0.037 | 0.731 ± 0.020 | 0.010 ± 0.002 | 0.781 ± 0.022 | 0.473 ± 0.037 | 0.166 ± 0.010 | 0.049 ± 0.030 | 0.446 ± 0.074 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.857 ± 0.057 | 0.818 ± 0.067 | 0.248 ± 0.026 | 0.379 ± 0.027 | 0.851 ± 0.012 | 0.963 ± 0.017 | 0.904 ± 0.014 |
| median / generator: unseen | 0.376 ± 0.014 | 0.671 ± 0.024 | 0.481 ± 0.016 | 0.113 ± 0.005 | 0.604 ± 0.007 | 0.639 ± 0.025 | 0.248 ± 0.066 | 0.283 ± 0.042 | 0.628 ± 0.041 | 0.946 ± 0.029 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.577 ± 0.072 | 0.207 ± 0.024 | 0.321 ± 0.013 | 0.251 ± 0.017 | 0.420 ± 0.022 | 0.842 ± 0.023 | 0.560 ± 0.016 |
| ema / grid_frequency: seen | 0.903 ± 0.015 | 0.683 ± 0.005 | 0.778 ± 0.006 | 0.007 ± 0.001 | 0.854 ± 0.004 | 0.447 ± 0.034 | 0.818 ± 0.021 | 0.116 ± 0.018 | 0.677 ± 0.009 | 0.996 ± 0.001 | 0.999 ± 0.001 | 0.999 ± 0.001 | 0.407 ± 0.029 | 0.822 ± 0.021 | 0.451 ± 0.005 | 0.583 ± 0.009 | 0.865 ± 0.015 | 0.837 ± 0.009 | 0.851 ± 0.008 |
| ema / grid_frequency: unseen | 0.423 ± 0.054 | 0.636 ± 0.009 | 0.506 ± 0.038 | 0.088 ± 0.021 | 0.646 ± 0.009 | 0.550 ± 0.035 | 0.756 ± 0.015 | 0.023 ± 0.008 | 0.824 ± 0.024 | 0.987 ± 0.004 | 0.998 ± 0.003 | 0.883 ± 0.021 | 0.054 ± 0.013 | 0.229 ± 0.039 | 0.517 ± 0.017 | 0.316 ± 0.037 | 0.838 ± 0.046 | 0.608 ± 0.020 | 0.704 ± 0.016 |
| ema / grid_frequency_100ms: seen | 0.955 ± 0.013 | 0.887 ± 0.014 | 0.920 ± 0.002 | 0.004 ± 0.001 | 0.965 ± 0.005 | 0.554 ± 0.062 | 0.852 ± 0.028 | 0.722 ± 0.017 | 0.992 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.005 | 0.908 ± 0.023 | 0.766 ± 0.031 | 0.831 ± 0.009 | 0.981 ± 0.003 | 0.996 ± 0.003 | 0.988 ± 0.003 |
| ema / grid_frequency_100ms: unseen | 0.796 ± 0.015 | 0.665 ± 0.022 | 0.724 ± 0.010 | 0.017 ± 0.002 | 0.807 ± 0.022 | 0.564 ± 0.044 | 0.842 ± 0.008 | 0.031 ± 0.032 | 0.840 ± 0.091 | 0.976 ± 0.009 | 1.000 ± 0.000 | 0.932 ± 0.044 | 0.185 ± 0.077 | 0.563 ± 0.006 | 0.465 ± 0.009 | 0.509 ± 0.007 | 0.879 ± 0.015 | 0.742 ± 0.045 | 0.804 ± 0.020 |
| ema / generator: seen | 0.859 ± 0.034 | 0.710 ± 0.022 | 0.777 ± 0.015 | 0.012 ± 0.003 | 0.845 ± 0.015 | 0.417 ± 0.010 | 0.633 ± 0.041 | 0.054 ± 0.037 | 0.549 ± 0.074 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.947 ± 0.057 | 0.885 ± 0.022 | 0.394 ± 0.022 | 0.545 ± 0.020 | 0.827 ± 0.045 | 0.984 ± 0.018 | 0.898 ± 0.019 |
| ema / generator: unseen | 0.408 ± 0.016 | 0.646 ± 0.033 | 0.499 ± 0.014 | 0.095 ± 0.011 | 0.588 ± 0.009 | 0.397 ± 0.086 | 0.599 ± 0.045 | 0.368 ± 0.070 | 0.131 ± 0.012 | 0.946 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.680 ± 0.066 | 0.251 ± 0.002 | 0.283 ± 0.019 | 0.266 ± 0.009 | 0.440 ± 0.027 | 0.889 ± 0.002 | 0.589 ± 0.025 |
| kalman / grid_frequency: seen | 0.916 ± 0.010 | 0.664 ± 0.012 | 0.769 ± 0.009 | 0.006 ± 0.001 | 0.852 ± 0.007 | 0.536 ± 0.018 | 0.756 ± 0.027 | 0.099 ± 0.011 | 0.557 ± 0.013 | 0.996 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.369 ± 0.035 | 0.840 ± 0.021 | 0.421 ± 0.009 | 0.561 ± 0.010 | 0.869 ± 0.005 | 0.826 ± 0.013 | 0.847 ± 0.009 |
| kalman / grid_frequency: unseen | 0.496 ± 0.081 | 0.607 ± 0.027 | 0.543 ± 0.051 | 0.063 ± 0.019 | 0.647 ± 0.032 | 0.564 ± 0.025 | 0.636 ± 0.084 | 0.026 ± 0.018 | 0.770 ± 0.047 | 0.950 ± 0.039 | 0.998 ± 0.002 | 0.869 ± 0.056 | 0.028 ± 0.015 | 0.297 ± 0.069 | 0.482 ± 0.043 | 0.364 ± 0.057 | 0.753 ± 0.146 | 0.581 ± 0.009 | 0.651 ± 0.061 |
| kalman / grid_frequency_100ms: seen | 0.946 ± 0.021 | 0.887 ± 0.025 | 0.915 ± 0.005 | 0.005 ± 0.002 | 0.961 ± 0.005 | 0.546 ± 0.070 | 0.848 ± 0.059 | 0.728 ± 0.063 | 0.991 ± 0.009 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.005 | 0.882 ± 0.041 | 0.755 ± 0.054 | 0.812 ± 0.018 | 0.973 ± 0.008 | 0.992 ± 0.004 | 0.982 ± 0.003 |
| kalman / grid_frequency_100ms: unseen | 0.808 ± 0.087 | 0.681 ± 0.106 | 0.731 ± 0.049 | 0.018 ± 0.011 | 0.809 ± 0.027 | 0.535 ± 0.054 | 0.765 ± 0.038 | 0.386 ± 0.285 | 0.906 ± 0.044 | 0.987 ± 0.012 | 0.328 ± 0.568 | 0.978 ± 0.013 | 0.629 ± 0.303 | 0.682 ± 0.061 | 0.446 ± 0.031 | 0.537 ± 0.017 | 0.645 ± 0.136 | 0.658 ± 0.119 | 0.640 ± 0.074 |
| kalman / generator: seen | 0.865 ± 0.016 | 0.684 ± 0.036 | 0.764 ± 0.028 | 0.011 ± 0.001 | 0.839 ± 0.024 | 0.528 ± 0.029 | 0.510 ± 0.002 | 0.052 ± 0.023 | 0.338 ± 0.037 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.968 ± 0.008 | 0.905 ± 0.010 | 0.334 ± 0.020 | 0.488 ± 0.021 | 0.831 ± 0.015 | 0.992 ± 0.003 | 0.904 ± 0.009 |
| kalman / generator: unseen | 0.452 ± 0.017 | 0.631 ± 0.009 | 0.527 ± 0.014 | 0.077 ± 0.004 | 0.615 ± 0.017 | 0.550 ± 0.032 | 0.575 ± 0.096 | 0.291 ± 0.056 | 0.058 ± 0.004 | 0.916 ± 0.073 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.636 ± 0.028 | 0.329 ± 0.026 | 0.297 ± 0.030 | 0.312 ± 0.026 | 0.468 ± 0.012 | 0.875 ± 0.042 | 0.609 ± 0.011 |

## Test 1, grid_frequency, at the baseline's false alarms

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.948 ± 0.003 | 0.770 ± 0.014 | 0.850 ± 0.008 | 0.004 ± 0.000 | 0.918 ± 0.004 | 0.853 ± 0.012 | 0.928 ± 0.020 | 0.073 ± 0.023 | 0.824 ± 0.016 | 0.998 ± 0.002 | 0.999 ± 0.001 | 1.000 ± 0.000 | 0.477 ± 0.043 | 0.953 ± 0.005 | 0.647 ± 0.015 | 0.770 ± 0.009 | 0.910 ± 0.008 | 0.863 ± 0.015 | 0.886 ± 0.011 |
| median | 0.932 ± 0.004 | 0.586 ± 0.004 | 0.720 ± 0.002 | 0.004 ± 0.000 | 0.803 ± 0.004 | 0.561 ± 0.031 | 0.184 ± 0.006 | 0.123 ± 0.022 | 0.643 ± 0.016 | 0.950 ± 0.009 | 0.999 ± 0.001 | 0.998 ± 0.002 | 0.238 ± 0.015 | 0.810 ± 0.025 | 0.285 ± 0.005 | 0.422 ± 0.009 | 0.830 ± 0.014 | 0.755 ± 0.004 | 0.791 ± 0.005 |
| ema | 0.939 ± 0.003 | 0.648 ± 0.015 | 0.767 ± 0.010 | 0.004 ± 0.000 | 0.854 ± 0.004 | 0.425 ± 0.027 | 0.777 ± 0.037 | 0.065 ± 0.006 | 0.621 ± 0.033 | 0.995 ± 0.003 | 0.999 ± 0.001 | 0.997 ± 0.000 | 0.305 ± 0.021 | 0.878 ± 0.005 | 0.418 ± 0.021 | 0.566 ± 0.018 | 0.894 ± 0.006 | 0.813 ± 0.011 | 0.851 ± 0.009 |
| kalman | 0.938 ± 0.003 | 0.641 ± 0.014 | 0.761 ± 0.009 | 0.004 ± 0.000 | 0.852 ± 0.007 | 0.533 ± 0.017 | 0.728 ± 0.038 | 0.075 ± 0.007 | 0.506 ± 0.030 | 0.996 ± 0.001 | 0.999 ± 0.001 | 0.999 ± 0.001 | 0.295 ± 0.021 | 0.882 ± 0.005 | 0.399 ± 0.015 | 0.549 ± 0.014 | 0.884 ± 0.011 | 0.811 ± 0.010 | 0.846 ± 0.009 |

## Test 1, grid_frequency_100ms, at the baseline's false alarms

| | precision | recall | f1 | false_alarms | pr_auc | recall_stuck | recall_spike | recall_noise | recall_oscillation | recall_sine | recall_ramp | recall_pattern | recall_uniform | precision_sensor_malfunction | recall_sensor_malfunction | f1_sensor_malfunction | precision_not_sensor_data | recall_not_sensor_data | f1_not_sensor_data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.913 ± 0.003 | 0.953 ± 0.007 | 0.933 ± 0.004 | 0.009 ± 0.001 | 0.984 ± 0.003 | 0.911 ± 0.026 | 0.924 ± 0.013 | 0.820 ± 0.033 | 0.989 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.848 ± 0.005 | 0.905 ± 0.014 | 0.875 ± 0.008 | 0.981 ± 0.002 | 1.000 ± 0.000 | 0.990 ± 0.001 |
| median | 0.899 ± 0.003 | 0.809 ± 0.017 | 0.852 ± 0.010 | 0.009 ± 0.001 | 0.870 ± 0.012 | 0.717 ± 0.030 | 0.021 ± 0.012 | 0.798 ± 0.040 | 0.997 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.005 | 0.740 ± 0.009 | 0.554 ± 0.051 | 0.633 ± 0.037 | 0.916 ± 0.018 | 0.967 ± 0.005 | 0.941 ± 0.008 |
| ema | 0.911 ± 0.003 | 0.923 ± 0.011 | 0.917 ± 0.005 | 0.009 ± 0.001 | 0.965 ± 0.005 | 0.609 ± 0.073 | 0.932 ± 0.027 | 0.856 ± 0.026 | 0.994 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.829 ± 0.004 | 0.837 ± 0.025 | 0.833 ± 0.014 | 0.979 ± 0.004 | 0.997 ± 0.002 | 0.988 ± 0.003 |
| kalman | 0.909 ± 0.003 | 0.911 ± 0.013 | 0.910 ± 0.006 | 0.009 ± 0.001 | 0.961 ± 0.005 | 0.582 ± 0.079 | 0.900 ± 0.018 | 0.819 ± 0.008 | 0.997 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.817 ± 0.009 | 0.801 ± 0.035 | 0.809 ± 0.020 | 0.968 ± 0.006 | 0.992 ± 0.004 | 0.980 ± 0.002 |

## False alarms of the baseline

| | windows | n_haar_d1_energy | sign_flip_share | diff_autocorr | rolling_variance_ratio | max_abs_step |
|---|---|---|---|---|---|---|
| grid_frequency: flagged clean | 204.667 ± 12.503 | 0.314 ± 0.015 | 0.715 ± 0.013 | -0.554 ± 0.010 | 1.773 ± 0.050 | 2.389 ± 0.023 |
| grid_frequency: unflagged clean | 48504.333 ± 27.502 | 0.036 ± 0.000 | 0.333 ± 0.000 | 0.379 ± 0.001 | 3.439 ± 0.003 | 0.885 ± 0.001 |
| grid_frequency: injected noise | 592.667 ± 27.154 | 0.285 ± 0.014 | 0.667 ± 0.000 | -0.473 ± 0.008 | 2.250 ± 0.050 | 2.669 ± 0.054 |
| grid_frequency_100ms: flagged clean | 96.333 ± 7.024 | 0.311 ± 0.016 | 0.662 ± 0.013 | -0.497 ± 0.017 | 42.554 ± 32.476 | 4.426 ± 0.301 |
| grid_frequency_100ms: unflagged clean | 10322.333 ± 36.364 | 0.247 ± 0.000 | 0.672 ± 0.000 | -0.529 ± 0.001 | 5.944 ± 0.008 | 1.325 ± 0.001 |
| grid_frequency_100ms: injected noise | 147.333 ± 8.737 | 0.336 ± 0.003 | 0.670 ± 0.006 | -0.501 ± 0.005 | 4.190 ± 0.132 | 3.701 ± 0.040 |
```

## 4. Argument

### 4.1 Why no filter passes

The rule fails on several counts for each filter; the first failure is enough.

| | false alarms 1 s | false alarms 100 ms | PR-AUC 1 s | PR-AUC 100 ms | largest recall drop, 1 s | largest recall drop, 100 ms |
|---|---|---|---|---|---|---|
| `none` | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.918 | 0.984 | | |
| `median` | 0.007 ± 0.001 | 0.005 ± 0.002 | 0.803 | 0.870 | spike 0.928 → 0.195 | spike 0.924 → 0.018 |
| `ema` | 0.007 ± 0.001 | 0.004 ± 0.001 | 0.854 | 0.965 | stuck 0.853 → 0.447 | stuck 0.911 → 0.554 |
| `kalman` | 0.006 ± 0.001 | 0.005 ± 0.002 | 0.852 | 0.961 | stuck 0.853 → 0.536 | stuck 0.911 → 0.546 |

- **1 s:** false alarms rise with every filter, so the first condition fails outright.
  Recall also drops beyond the tolerance on stuck values, spikes, oscillation and
  `uniform`.
- **100 ms:** false alarms fall by more than the floor, but stuck values (91 % to
  55-66 %) and noise (82 % to 71-73 %) drop far beyond seed noise, and the median filter
  erases spikes.
- **Cost is not the issue:** each filter adds a few milliseconds (p50) per live-sized
  window (42 sensors × 200 readings): about 2 ms on an idle machine, 6-9 ms in the run
  pasted above, which ran on a loaded one.
- **The rows the rule does not gate say the same:** on the generator false alarms rise
  (0.015 to 0.023-0.037) and PR-AUC falls (0.887 to 0.78-0.85).

### 4.2 Noise recall, at the same false-alarm rate

Each filter re-picks its own threshold, so at the live threshold the filters flag
different shares of clean windows; their 1 s noise recall rises (0.073 to 0.099-0.177)
while their false alarms rise too (0.004 to 0.006-0.007). At the baseline's false-alarm
rate (test 1 recall, mean ± sd over the seeds):

| | noise 1 s | spike 1 s | stuck 1 s | noise 100 ms | spike 100 ms | stuck 100 ms |
|---|---|---|---|---|---|---|
| `none` | 0.073 ± 0.023 | 0.928 ± 0.020 | 0.853 ± 0.012 | 0.820 ± 0.033 | 0.924 ± 0.013 | 0.911 ± 0.026 |
| `median` | 0.123 ± 0.022 | 0.184 ± 0.006 | 0.561 ± 0.031 | 0.798 ± 0.040 | 0.021 ± 0.012 | 0.717 ± 0.030 |
| `ema` | 0.065 ± 0.006 | 0.777 ± 0.037 | 0.425 ± 0.027 | 0.856 ± 0.026 | 0.932 ± 0.027 | 0.609 ± 0.073 |
| `kalman` | 0.075 ± 0.007 | 0.728 ± 0.038 | 0.533 ± 0.017 | 0.819 ± 0.008 | 0.900 ± 0.018 | 0.582 ± 0.079 |

- **EMA and Kalman:** their 1 s noise gain was the looser threshold; at the same false
  alarms they catch what no filter catches. On 100 ms EMA's noise recall is about one
  seed sd higher (0.856 vs 0.820), within seed noise.
- **Median:** keeps a 1 s noise gain (0.073 to 0.123, about two sds), but it is the
  filter that erases spikes (0.928 to 0.184 at 1 s, 0.924 to 0.021 at 100 ms).
- **Stuck values fall with every filter at any threshold** (1 s 0.853 to 0.43-0.56,
  100 ms 0.911 to 0.58-0.72): smoothing makes every healthy window flatter (section
  4.3).
- So the comparison at one operating point says the same as the rule: no filter makes
  the model better at noise without making it worse at other kinds.

### 4.3 What the baseline's false alarms are

- **1 s: they look like noise.** The 205 clean windows a seed flags (of about 48,700)
  have the texture of the injected noise windows, not of the clean windows the model
  lets through: finest-scale energy share 0.314 (injected noise 0.285, unflagged clean
  0.036), steps changing sign 72 % of the time (67 %, 33 %), each step anti-correlated
  with the next (-0.55, -0.47, +0.38). So healthy jitter does trigger them. But a
  filter cannot separate the two: it smooths the injected noise exactly as it smooths
  the jitter, so the model loses both, and its own threshold, re-picked on the
  smoothed windows, ends up flagging more clean windows, not fewer.
- **100 ms: they look like bursts and spikes, not noise.** The 96 flagged clean windows
  have the noise texture of the unflagged ones (finest-scale energy 0.311 vs 0.247,
  sign flips 66 % vs 67 %), but a much larger rolling-variance ratio (42.6 vs 5.9) and
  largest step (4.4 vs 1.3 robust spreads). There is no extra noise for a filter to
  remove; the false-alarm drop the filters buy here comes from the model seeing less,
  and the stuck and noise faults go with it.
- **Why stuck values suffer:** a stuck value shows as a window that is flatter than the
  sensor's normal variation. A filter makes every healthy window flatter, so the
  difference the model learned shrinks (stuck recall 85-91 % to 45-66 %).

### 4.4 What the filters do help: an unseen, much noisier source

Reported only (not gated): a model trained without the generator scores the generator
better when the series are filtered (PR-AUC 0.201 without a filter, 0.588-0.615 with
one), and the same holds for the 100 ms source held out (0.733 to 0.807-0.809 with
`ema` or `kalman`; `median` 0.642). Held out, 1 s grid gets worse with `ema` and
`kalman` (0.693 to 0.646-0.647) and slightly better with `median` (0.709). Smoothing
pulls a much noisier source closer to what the model trained on. But the generator's
noise is synthetic and far above real sensors', the in-source cost above is large, and
the agreed rule judges in-source real data; this is a lead for a source the model has
never seen, not a reason to clean.

## 5. Recommendation

Do not add a cleaning step: the short-window features stay on the raw series, and #66
closes with these numbers. The 1 s false alarms are noise-like windows, so the place to
work on them is the model's view of noise (`research/short_window/results.md` section
6, item 3: what separates injected noise from normal 1 s variation), not a filter in
front of it.

## 6. Caveats

- **One setting per filter.** A gentler filter (a 3-reading median, a larger EMA alpha)
  would lose fewer faults but also remove less; with false alarms rising on 1 s for all
  three, a gentler one is unlikely to make them fall.
- **Grid frequency only.** It is the only real source fast enough for a 20 s window;
  noisier real sensor types at this rate are not available to test.
- **The generator and unseen sources do not gate** (decided before the run); section
  4.4 reports them.
- **The same-false-alarm comparison picks its threshold on the test windows** (section
  4.2): fine for comparing filters at one operating point, not a threshold to deploy.
- **The profile compares texture, not amplitude:** its five columns are scale-free, so
  it shows what the flagged windows look like, not how much raw jitter they carry.
- **The baseline was rebuilt** with the merged #96 code (the earlier cached tables were
  from before the merge); its numbers match `research/short_window/results.md`.
