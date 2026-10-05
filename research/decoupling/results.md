# Signal decoupling: which method generalizes across sensor types? (#9)

## 1. Question

**Short answer.**

- With Isolation Forest, `haar` and `db4` raise PR-AUC on seen and unseen sensor types
  alike: unseen-type PR-AUC 0.755 and 0.732, against 0.646 for `none` (0.545 `fft`,
  0.479 `ssa`). No method narrows the generalization gap (point 4 of section 4).
- With XGBoost no method is consistently better: pooled unseen-type PR-AUC is 0.769-0.779
  for all five, and per held-out type the order changes.
- No method fixes the unseen "light" type (F1 0.17-0.23 for every method and both models).
  Unseen-type F1 stays at 0.404-0.441 for XGBoost and 0.298-0.501 for Isolation Forest,
  whatever the method.
- By the ranking rule the winner is `haar` (see section 6).

The #9 "signal decoupling" step decomposes each sensor's raw signal into components. The
review of PR #45 asked that decoupling should not optimise for one sensor type, and that
the research use real sensor data. So the question is: **which decoupling method gives
anomaly features that still work on a sensor type the model never saw in training?**

Methods compared (each adds four numbers to the shared base features, which are
statistical, ordering and spatial-delta features):

- `none`: no decoupling, only the base features.
- `fft`: `fft_low`, `fft_mid`, `fft_high`, `fft_peak` (energy share in the low, middle and
  high third of the spectrum, and the peak frequency).
- `haar`: `haar_d1_energy`, `haar_d2_energy`, `haar_d3_energy`, `haar_d1_max_abs`
  (Haar wavelet detail energy per level, and the largest level-1 detail).
- `db4`: `db4_d1_energy`, `db4_d2_energy`, `db4_d3_energy`, `db4_d1_max_abs` (the same with
  a Daubechies-4 wavelet; smooth edge handling, so a steady trend does not look like a
  spike. The same smoothing damps a jump on the newest sample: for a 0.1 jump at the last
  reading, `db4_d1_max_abs` is 0.023 against 0.071 for `haar`; measured separately with a
  one-off script).
- `ssa`: `ssa_trend`, `ssa_oscillation`, `ssa_noise`, `ssa_first_ratio` (singular
  spectrum analysis: the first three are the energy share of the first component, of
  components 2-3, and of the rest; `ssa_first_ratio` is the first singular value divided
  by the sum of all singular values, a ratio and not an energy share).

## 2. Setup

- **Data**: Intel Berkeley Research Lab, 54 motes, Feb 28 - Apr 5 2004, one reading about
  every 31 s with temperature, humidity, light and battery voltage. After dropping
  malformed lines, mote ids above 54 and the 65535 epoch artefact, 2,210,054 readings
  from 52 motes remain (counted with the loader, `research/intel_lab.py`). The files are
  downloaded once to a cache outside the repo (`~/.cache/guardian_layer/intel_lab/`).
- **Three sensor types**: temperature, humidity, light. Voltage is never given to the
  model; it is only used to find real faults. A reading is a **real fault** if the voltage
  is below 2.4 V or a value is impossible (temperature outside 0-50 C, humidity outside
  0-100 %, light below 0). That is 27.2 % of the loaded readings (same count), concentrated
  late in the study when batteries die. Windows with a real fault are kept apart and are
  never used for training or scoring in this experiment.
- **Time rescaling**: one real reading (about 31 s) becomes 1 s, so a 20 s window holds
  about 20 consecutive readings of one mote. Windows are non-overlapping 20 s windows of
  the rescaled time, all sensors together (the spatial deltas need peers). Mote x/y
  positions become lat/lon offsets.
- **Labels (binary, 1 = data wrong)**: in a seeded random 10 % of the sensor-windows
  without a real fault, one of 6 faults is injected into that sensor's values:
  `stuck`, `spike`, `drift`, `noise`, `oscillation`, `spoof` (shapes and sizes in
  `research/injection.py`, scaled by each type's normal spread, the standard deviation of
  its normal training values). An injected fault that would change no value (for example
  `stuck` on a window that is already flat) is not labelled 1. Packet problems
  (duplicates, replays, disorder) are neither injected nor labelled 1: deduplication
  handles them before the model.
- **Split**: by epoch number, which is only approximately by time (see the caveat "The
  epoch is not a shared clock"): the first 70 % of the epoch range trains, the rest
  tests. With real-fault windows set aside there are 234,618 training and 30,486 test
  sensor-windows (10,162 per type in the test period), the same for every injection seed;
  about 9.4 % of the training and 9.0-9.3 % of the test sensor-windows are labelled 1
  (counts from a `build_dataset` call per injection seed with a one-off snippet, not a
  committed script).
- **Normalization** is fixed (range scaling) for all methods. It is not part of the
  comparison.
- **Setups**: for each type T, train on the other two types (training period) and test on
  T (test period): "unseen T". Reference: train and test on all three types. The
  **generalization gap** is the all-types score minus the mean unseen-type score.
- **Models**: Isolation Forest (unsupervised; contamination set to the training positive
  share, which uses the labels) and XGBoost (`xgboost-cpu`, binary classifier,
  `scale_pos_weight` = negatives / positives, other settings default, 0.5 threshold).
  Neither is tuned.
- **Seeds**: 3 injection seeds (0-2). Isolation Forest also has 5 model seeds, so its
  all-types cells are 15 runs; XGBoost has one run per injection seed (3). "Unseen type"
  cells pool the three held-out types (45 runs for Isolation Forest, 9 for XGBoost).
  Every cell is mean ± sample sd.
- **Metrics**: precision, recall, F1 (at the model's own threshold) and PR-AUC (threshold
  free). Recall per injected fault kind is in the detail tables.
- **Reproduce**: `uv run python research/decoupling/compare.py` (several minutes on 16
  cores; everything is seeded). On Windows, printing "±" to a redirected file may need
  `PYTHONIOENCODING=utf-8`, for example (Git Bash syntax)
  `PYTHONIOENCODING=utf-8 uv run python research/decoupling/compare.py > exp1.txt`.

## 3. Results

Output of the script, pasted verbatim (cells are mean ± sample sd; a gap is the difference
of two means):

```
## isolation_forest: summary

| | all types f1 | unseen type f1 | gap f1 | all types pr_auc | unseen type pr_auc | gap pr_auc |
|---|---|---|---|---|---|---|
| none | 0.521 ± 0.018 | 0.390 ± 0.138 | 0.131 | 0.615 ± 0.023 | 0.646 ± 0.183 | -0.032 |
| fft | 0.498 ± 0.030 | 0.334 ± 0.103 | 0.165 | 0.570 ± 0.034 | 0.545 ± 0.201 | 0.024 |
| haar | 0.657 ± 0.030 | 0.501 ± 0.201 | 0.155 | 0.733 ± 0.018 | 0.755 ± 0.083 | -0.021 |
| db4 | 0.627 ± 0.030 | 0.481 ± 0.189 | 0.146 | 0.720 ± 0.016 | 0.732 ± 0.095 | -0.012 |
| ssa | 0.437 ± 0.021 | 0.298 ± 0.088 | 0.140 | 0.494 ± 0.028 | 0.479 ± 0.201 | 0.015 |

## isolation_forest: detail

| | precision | recall | f1 | pr_auc | recall_stuck | recall_spike | recall_drift | recall_noise | recall_oscillation | recall_spoof |
|---|---|---|---|---|---|---|---|---|---|---|
| none / all types | 0.431 ± 0.022 | 0.657 ± 0.015 | 0.521 ± 0.018 | 0.615 ± 0.023 | 0.058 ± 0.014 | 0.986 ± 0.010 | 0.541 ± 0.028 | 0.866 ± 0.024 | 0.876 ± 0.037 | 0.422 ± 0.032 |
| none / unseen temperature | 0.363 ± 0.059 | 0.592 ± 0.017 | 0.448 ± 0.047 | 0.441 ± 0.057 | 0.062 ± 0.029 | 0.990 ± 0.015 | 0.403 ± 0.068 | 0.896 ± 0.035 | 0.914 ± 0.051 | 0.141 ± 0.045 |
| none / unseen humidity | 0.799 ± 0.082 | 0.379 ± 0.031 | 0.513 ± 0.038 | 0.627 ± 0.044 | 0.005 ± 0.006 | 0.905 ± 0.047 | 0.108 ± 0.036 | 0.621 ± 0.067 | 0.564 ± 0.085 | 0.014 ± 0.007 |
| none / unseen light | 0.116 ± 0.016 | 0.980 ± 0.007 | 0.208 ± 0.026 | 0.871 ± 0.008 | 0.675 ± 0.114 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| fft / all types | 0.432 ± 0.037 | 0.589 ± 0.019 | 0.498 ± 0.030 | 0.570 ± 0.034 | 0.077 ± 0.019 | 0.945 ± 0.020 | 0.383 ± 0.010 | 0.851 ± 0.027 | 0.726 ± 0.068 | 0.381 ± 0.040 |
| fft / unseen temperature | 0.405 ± 0.044 | 0.462 ± 0.028 | 0.430 ± 0.030 | 0.398 ± 0.054 | 0.064 ± 0.015 | 0.916 ± 0.041 | 0.123 ± 0.034 | 0.833 ± 0.040 | 0.639 ± 0.076 | 0.049 ± 0.014 |
| fft / unseen humidity | 0.450 ± 0.067 | 0.316 ± 0.034 | 0.370 ± 0.040 | 0.417 ± 0.037 | 0.064 ± 0.009 | 0.786 ± 0.056 | 0.023 ± 0.009 | 0.645 ± 0.053 | 0.298 ± 0.118 | 0.051 ± 0.021 |
| fft / unseen light | 0.112 ± 0.007 | 0.978 ± 0.002 | 0.201 ± 0.011 | 0.821 ± 0.024 | 0.686 ± 0.032 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.987 ± 0.014 |
| haar / all types | 0.617 ± 0.051 | 0.704 ± 0.012 | 0.657 ± 0.030 | 0.733 ± 0.018 | 0.018 ± 0.012 | 0.996 ± 0.002 | 0.648 ± 0.053 | 0.981 ± 0.012 | 1.000 ± 0.001 | 0.362 ± 0.043 |
| haar / unseen temperature | 0.587 ± 0.119 | 0.618 ± 0.015 | 0.596 ± 0.064 | 0.669 ± 0.046 | 0.016 ± 0.021 | 0.996 ± 0.006 | 0.507 ± 0.084 | 0.980 ± 0.015 | 1.000 ± 0.002 | 0.046 ± 0.031 |
| haar / unseen humidity | 0.961 ± 0.048 | 0.524 ± 0.020 | 0.678 ± 0.024 | 0.739 ± 0.027 | 0.000 ± 0.002 | 0.976 ± 0.008 | 0.192 ± 0.052 | 0.901 ± 0.037 | 0.975 ± 0.027 | 0.007 ± 0.007 |
| haar / unseen light | 0.131 ± 0.017 | 0.973 ± 0.006 | 0.230 ± 0.026 | 0.855 ± 0.008 | 0.557 ± 0.094 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.999 ± 0.004 |
| db4 / all types | 0.582 ± 0.049 | 0.682 ± 0.014 | 0.627 ± 0.030 | 0.720 ± 0.016 | 0.020 ± 0.012 | 0.996 ± 0.002 | 0.503 ± 0.023 | 0.987 ± 0.008 | 0.998 ± 0.002 | 0.371 ± 0.038 |
| db4 / unseen temperature | 0.536 ± 0.101 | 0.586 ± 0.017 | 0.554 ± 0.055 | 0.635 ± 0.043 | 0.025 ± 0.028 | 0.997 ± 0.006 | 0.286 ± 0.054 | 0.982 ± 0.012 | 0.997 ± 0.003 | 0.053 ± 0.035 |
| db4 / unseen humidity | 0.948 ± 0.048 | 0.509 ± 0.019 | 0.662 ± 0.022 | 0.709 ± 0.026 | 0.000 ± 0.002 | 0.976 ± 0.010 | 0.096 ± 0.027 | 0.931 ± 0.035 | 0.952 ± 0.046 | 0.007 ± 0.006 |
| db4 / unseen light | 0.130 ± 0.014 | 0.972 ± 0.007 | 0.229 ± 0.021 | 0.851 ± 0.010 | 0.553 ± 0.105 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.999 ± 0.003 |
| ssa / all types | 0.361 ± 0.024 | 0.555 ± 0.015 | 0.437 ± 0.021 | 0.494 ± 0.028 | 0.080 ± 0.018 | 0.930 ± 0.026 | 0.416 ± 0.013 | 0.788 ± 0.046 | 0.581 ± 0.050 | 0.378 ± 0.040 |
| ssa / unseen temperature | 0.370 ± 0.045 | 0.427 ± 0.033 | 0.394 ± 0.030 | 0.302 ± 0.040 | 0.084 ± 0.028 | 0.891 ± 0.053 | 0.188 ± 0.036 | 0.744 ± 0.055 | 0.482 ± 0.090 | 0.052 ± 0.032 |
| ssa / unseen humidity | 0.432 ± 0.066 | 0.235 ± 0.035 | 0.304 ± 0.045 | 0.386 ± 0.054 | 0.013 ± 0.015 | 0.708 ± 0.095 | 0.022 ± 0.012 | 0.513 ± 0.081 | 0.105 ± 0.052 | 0.022 ± 0.017 |
| ssa / unseen light | 0.108 ± 0.007 | 0.981 ± 0.004 | 0.195 ± 0.011 | 0.750 ± 0.027 | 0.709 ± 0.058 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.002 | 1.000 ± 0.000 | 0.995 ± 0.008 |
```

```
## xgboost: summary

| | all types f1 | unseen type f1 | gap f1 | all types pr_auc | unseen type pr_auc | gap pr_auc |
|---|---|---|---|---|---|---|
| none | 0.854 ± 0.010 | 0.415 ± 0.203 | 0.439 | 0.946 ± 0.005 | 0.777 ± 0.095 | 0.170 |
| fft | 0.855 ± 0.005 | 0.408 ± 0.210 | 0.446 | 0.945 ± 0.004 | 0.779 ± 0.086 | 0.166 |
| haar | 0.857 ± 0.010 | 0.404 ± 0.227 | 0.453 | 0.948 ± 0.005 | 0.778 ± 0.098 | 0.170 |
| db4 | 0.861 ± 0.007 | 0.419 ± 0.224 | 0.442 | 0.948 ± 0.006 | 0.769 ± 0.102 | 0.180 |
| ssa | 0.857 ± 0.007 | 0.441 ± 0.232 | 0.417 | 0.946 ± 0.005 | 0.775 ± 0.120 | 0.171 |

## xgboost: detail

| | precision | recall | f1 | pr_auc | recall_stuck | recall_spike | recall_drift | recall_noise | recall_oscillation | recall_spoof |
|---|---|---|---|---|---|---|---|---|---|---|
| none / all types | 0.801 ± 0.022 | 0.915 ± 0.010 | 0.854 ± 0.010 | 0.946 ± 0.005 | 0.436 ± 0.031 | 0.993 ± 0.005 | 1.000 ± 0.000 | 0.987 ± 0.012 | 0.999 ± 0.001 | 0.930 ± 0.021 |
| none / unseen temperature | 0.309 ± 0.076 | 0.843 ± 0.009 | 0.449 ± 0.082 | 0.773 ± 0.074 | 0.353 ± 0.028 | 0.963 ± 0.016 | 0.912 ± 0.048 | 0.962 ± 0.030 | 0.986 ± 0.008 | 0.792 ± 0.015 |
| none / unseen humidity | 0.485 ± 0.028 | 0.882 ± 0.005 | 0.625 ± 0.024 | 0.874 ± 0.008 | 0.579 ± 0.004 | 0.952 ± 0.026 | 0.972 ± 0.014 | 0.956 ± 0.020 | 0.988 ± 0.001 | 0.809 ± 0.025 |
| none / unseen light | 0.094 ± 0.008 | 0.996 ± 0.000 | 0.171 ± 0.013 | 0.684 ± 0.057 | 0.929 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| fft / all types | 0.805 ± 0.015 | 0.911 ± 0.008 | 0.855 ± 0.005 | 0.945 ± 0.004 | 0.423 ± 0.018 | 0.992 ± 0.002 | 1.000 ± 0.000 | 0.988 ± 0.013 | 1.000 ± 0.000 | 0.919 ± 0.015 |
| fft / unseen temperature | 0.260 ± 0.031 | 0.859 ± 0.010 | 0.398 ± 0.038 | 0.780 ± 0.028 | 0.416 ± 0.063 | 0.974 ± 0.009 | 0.949 ± 0.032 | 0.950 ± 0.041 | 0.985 ± 0.008 | 0.807 ± 0.006 |
| fft / unseen humidity | 0.522 ± 0.055 | 0.878 ± 0.005 | 0.653 ± 0.043 | 0.877 ± 0.010 | 0.547 ± 0.020 | 0.941 ± 0.015 | 0.984 ± 0.003 | 0.958 ± 0.023 | 0.986 ± 0.010 | 0.816 ± 0.020 |
| fft / unseen light | 0.095 ± 0.008 | 0.994 ± 0.003 | 0.173 ± 0.014 | 0.681 ± 0.013 | 0.899 ± 0.054 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| haar / all types | 0.807 ± 0.017 | 0.915 ± 0.010 | 0.857 ± 0.010 | 0.948 ± 0.005 | 0.447 ± 0.037 | 0.995 ± 0.003 | 0.997 ± 0.003 | 0.986 ± 0.011 | 0.999 ± 0.002 | 0.924 ± 0.021 |
| haar / unseen temperature | 0.225 ± 0.040 | 0.877 ± 0.008 | 0.356 ± 0.051 | 0.759 ± 0.073 | 0.482 ± 0.082 | 0.972 ± 0.005 | 0.928 ± 0.053 | 0.953 ± 0.037 | 0.985 ± 0.021 | 0.876 ± 0.037 |
| haar / unseen humidity | 0.560 ± 0.049 | 0.885 ± 0.009 | 0.685 ± 0.034 | 0.885 ± 0.002 | 0.600 ± 0.032 | 0.950 ± 0.017 | 0.980 ± 0.007 | 0.952 ± 0.015 | 0.983 ± 0.014 | 0.815 ± 0.030 |
| haar / unseen light | 0.094 ± 0.009 | 0.995 ± 0.002 | 0.172 ± 0.015 | 0.689 ± 0.056 | 0.923 ± 0.030 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| db4 / all types | 0.812 ± 0.011 | 0.917 ± 0.010 | 0.861 ± 0.007 | 0.948 ± 0.006 | 0.459 ± 0.032 | 0.994 ± 0.004 | 0.999 ± 0.001 | 0.985 ± 0.011 | 1.000 ± 0.000 | 0.928 ± 0.022 |
| db4 / unseen temperature | 0.268 ± 0.077 | 0.871 ± 0.013 | 0.406 ± 0.087 | 0.766 ± 0.044 | 0.451 ± 0.117 | 0.974 ± 0.021 | 0.932 ± 0.018 | 0.955 ± 0.030 | 0.988 ± 0.005 | 0.856 ± 0.018 |
| db4 / unseen humidity | 0.555 ± 0.022 | 0.879 ± 0.015 | 0.680 ± 0.015 | 0.885 ± 0.005 | 0.546 ± 0.040 | 0.942 ± 0.025 | 0.982 ± 0.002 | 0.960 ± 0.021 | 0.990 ± 0.003 | 0.818 ± 0.021 |
| db4 / unseen light | 0.094 ± 0.008 | 0.997 ± 0.001 | 0.172 ± 0.014 | 0.655 ± 0.006 | 0.955 ± 0.010 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| ssa / all types | 0.810 ± 0.011 | 0.910 ± 0.010 | 0.857 ± 0.007 | 0.946 ± 0.005 | 0.417 ± 0.036 | 0.992 ± 0.002 | 1.000 ± 0.000 | 0.986 ± 0.012 | 0.999 ± 0.001 | 0.919 ± 0.016 |
| ssa / unseen temperature | 0.308 ± 0.081 | 0.870 ± 0.024 | 0.450 ± 0.090 | 0.802 ± 0.043 | 0.397 ± 0.048 | 0.977 ± 0.011 | 0.962 ± 0.033 | 0.968 ± 0.035 | 1.000 ± 0.000 | 0.837 ± 0.060 |
| ssa / unseen humidity | 0.579 ± 0.050 | 0.877 ± 0.004 | 0.697 ± 0.038 | 0.887 ± 0.013 | 0.548 ± 0.022 | 0.952 ± 0.026 | 0.982 ± 0.008 | 0.948 ± 0.025 | 0.981 ± 0.021 | 0.818 ± 0.013 |
| ssa / unseen light | 0.096 ± 0.008 | 0.993 ± 0.003 | 0.174 ± 0.013 | 0.637 ± 0.083 | 0.882 ± 0.048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
```

Ranking number used below (computed by hand from the two summary tables): the mean of the
two models' unseen-type PR-AUC is, for `none`, (0.646 + 0.777) / 2 = 0.7115; `fft`
(0.545 + 0.779) / 2 = 0.662; `haar` (0.755 + 0.778) / 2 = 0.7665; `db4`
(0.732 + 0.769) / 2 = 0.7505; `ssa` (0.479 + 0.775) / 2 = 0.627.

## 4. Argument

1. **XGBoost: we see no consistent difference between the methods.** The pooled
   unseen-type PR-AUC means are 0.769-0.779 for all five methods, a spread of about
   0.010, and all-types PR-AUC is 0.945-0.948. The sd of the pooled column (0.086-0.120)
   mostly reflects differences between the held-out types (for example `none` has
   unseen PR-AUC 0.773 on temperature, 0.874 on humidity and 0.684 on light), so it is
   not a fair yardstick for the methods. Per held-out type the methods differ more:
   temperature 0.759 (`haar`) to 0.802 (`ssa`), humidity 0.874 (`none`) to 0.887 (`ssa`),
   light 0.637 (`ssa`) to 0.689 (`haar`), i.e. up to about 0.05, but no method leads
   across the types (`ssa` is best on temperature and humidity and lowest on light), and
   each of these cells rests on 3 injection seeds with sds up to 0.083. So the data shows
   no consistent gain or loss from any decoupling method for XGBoost; it cannot rule out
   small per-type effects. The pooled unseen-type F1 values (0.404-0.441) are likewise
   dominated by type differences (for `none`: 0.449, 0.625 and 0.171).
2. **Isolation Forest (needs no labelled faults for the model itself; labels only set its
   contamination): the methods differ.** Unseen-type PR-AUC:
   `haar` 0.755, `db4` 0.732, `none` 0.646, `fft` 0.545, `ssa` 0.479. The all-types
   reference has the same order (0.733, 0.720, 0.615, 0.570, 0.494; sd 0.016-0.034), and
   the step from {`haar`, `db4`} to {`none`, `fft`, `ssa`} there is several sds. Per
   held-out type, the wavelet methods beat `none` on temperature (haar 0.669, db4 0.635 vs
   0.441) and on humidity (0.739, 0.709 vs 0.627) and are slightly below it on light
   (0.855, 0.851 vs 0.871). `fft` and `ssa` are below `none` on all three types (on
   humidity 0.417 and 0.386 vs 0.627). A possible reason (not measured here): `fft` and
   `ssa` add shares that vary a lot between ordinary windows, and Isolation Forest splits
   on randomly chosen features, so many splits go to features where faults do not stand
   out.
3. **Winner by the rule** (rank by the mean of the two models' unseen-type PR-AUC means;
   ties within 0.01 go to the smaller PR-AUC gap): `haar` 0.7665, `db4` 0.7505, `none`
   0.7115, `fft` 0.662, `ssa` 0.627. `haar` leads `db4` by 0.016, more than the 0.01
   tie band, so no tie-break is needed. It is still a narrow call: `haar` and `db4`
   differ by 0.023 in Isolation Forest unseen PR-AUC (sds 0.083 and 0.095) and by 0.013 in
   all-types PR-AUC (sds 0.018 and 0.016, about one sd).
4. **Generalization gap.** For XGBoost the PR-AUC gap is 0.166-0.180 for every method
   (about 0.95 on all types falls to about 0.77 on an unseen type) and the F1 gap is
   0.417-0.453. For Isolation Forest the PR-AUC gap is between -0.032 and +0.024. It does
   not order the methods: it is small against the 0.083-0.201 sd of the unseen column. A
   negative gap (`none`, `haar`, `db4`) only means the unseen-type mean is higher than the
   all-types value; one possible reason is that the all-types PR-AUC ranks the three types
   in one pool while the unseen column averages three separate per-type rankings (not
   checked). The F1 gap for Isolation Forest is 0.131-0.165, so what fails to transfer is
   probably mostly the decision threshold, not the ranking (inference, not tested).
5. **"Unseen light" collapses for every method and both models.** F1 is 0.17-0.23,
   with precision 0.09-0.13 (about the share of positives) and recall 0.97-1.00: nearly
   every light window is flagged. Light's normal behaviour (lamps and daylight switching
   it between near-zero and bright) differs from the slow temperature and humidity
   signals the model trained on, so ordinary light windows look abnormal to it
   (explanation by inference; the scripts do not measure it). PR-AUC on light is still far
   above the share of positives (0.64-0.87), so the scores rank faults high; the
   threshold is what fails. No decoupling method fixes this: unseen-light F1 is
   0.171-0.174 for all five XGBoost methods and 0.195-0.230 for Isolation Forest.
6. **`stuck` is the hardest kind on real data.** In the all-types setup it has the lowest
   recall of the six kinds for Isolation Forest with every method (0.018-0.080) and for
   XGBoost (0.417-0.459; the next lowest, `spoof`, is 0.919-0.930). A plausible reason
   (inference): temperature and humidity change slowly, so a sensor frozen late in a window
   changes few values. `stuck` also has the fewest labelled windows because a freeze on an
   already flat window is left unlabelled (for injection seed 0, 340 `stuck` windows in
   the test period against 457-504 for the other kinds). `spoof` is also weak for
   Isolation Forest (0.362-0.422 on all types, at most 0.141 on unseen temperature or
   humidity); XGBoost catches it (0.79-0.88 on unseen temperature and humidity). In the
   unseen-light rows recall is high for every kind, except `stuck` with Isolation Forest
   (0.553-0.709), only because almost everything is flagged.

## 5. Caveats

- **Time rescaling**: real readings are 31 s apart; treating them as 1 s apart means a
  20 s window covers about 10 minutes of real time, so the frequency and wavelet levels
  describe real behaviour on a slow time scale, not seconds.
- **Injected faults are large.** Measured separately with a one-off script: the "spread"
  that sizes them is each type's global std of normal training values (3.42 C, 6.28 %,
  527 lux), 70-200 times the median within-window std (0.031 C, 0.086 %, 2.6 lux). With
  injection seed 0, 35.9 % of injected windows contain a value outside the type's range,
  which the rule checks before the model would already catch (light: 96-100 % for every
  kind except `stuck`; temperature spikes 749 of 1417; humidity spikes 620 of 1423). This
  makes "works on injected faults" flattering and helps explain unseen-light recall near
  1.0 (point 5). Proper fix, not done: size faults by within-window spread, or score only
  in-range injected windows.
- **The epoch is not a shared clock.** Measured separately with a one-off script from the
  raw file's date and time columns: motes restart their epoch counters, so one 20-epoch
  window mixes calendar times. About 14.0 % of readings are more than 7 days from the
  median time of their window. Training readings span days 0.2-28 after Feb 28 and test
  readings days 16-34 (p1-p99), and 15.9 % of the training readings are dated after the
  test median. So the "split by time" is only approximate, and spatial deltas sometimes
  compare readings from different weeks. All methods see the same windows, so the ranking
  probably holds (inference). Proper fix, not done: build the rescaled index and the split
  from the real timestamp.
- **The `ssa` summary cannot tell trend from oscillation.** Measured separately with a
  one-off script: after centering, a linear ramp gives `ssa_trend` 0.559 and
  `ssa_oscillation` 0.441, and a pure sine 0.517 and 0.483 (rank 2 in both). So `ssa`'s
  last place is a verdict on this 4-number summary, not on SSA itself.
- **Injected faults are still designed by us.** Their shapes and sizes (multiples of the
  type's normal spread) are our choice, so recall per kind depends on those choices. Real
  faults are used only in the general-model check, not here.
- **One dataset, one indoor lab, three sensor types.** The results may not carry over to
  outdoor sensors, other physical quantities or other layouts.
- **Default hyperparameters** for both models, no tuning. Isolation Forest's contamination
  is set from the training labels, which an unlabelled deployment would have to estimate.
- **XGBoost's 0.5 threshold is not recalibrated for an unseen type.** F1 on an unseen
  type mixes ranking and threshold; PR-AUC is the threshold-free view.
- **The ± values cover injection and model seeds only**, not other data. In the
  unseen-type column the sd also contains the differences between the three held-out types
  (45 or 9 runs pooled), so it is not a seed-noise level; read the per-type rows in the
  detail tables. XGBoost all-types cells rest on 3 runs. No significance test was run:
  "within the noise" means a difference smaller than the sd, nothing more.
- **After setting aside real-fault windows the test period is thin**: about 30,000 test
  sensor-windows, about 10,000 per held-out type, because batteries die late and many
  test-period windows are real faults (101,415 of 131,901 test-period sensor-windows,
  76.9 %, identical for all injection seeds; counted with the same one-off snippet).
- **Real-fault readings of one mote still enter the spatial deltas of the clean motes in
  the same window**, because the neighbour comparison uses every sensor present in the
  window.
- **The unseen-type result pools the three held-out types with seed variation.** One
  number hides large differences between types (light vs humidity, point 5).

## 6. Recommendation for `DEFAULT_METHOD`

By the ranking rule the winner is **`haar`** (mean unseen-type PR-AUC 0.7665; `db4` is
close behind at 0.7505). The evidence: for Isolation Forest (no labelled faults needed
for the model itself; labels only set its contamination), `haar` and `db4` are ahead of
`none` on temperature and humidity and in the all-types reference (all-types F1 0.657
and 0.627 vs 0.521; unseen PR-AUC 0.755 and 0.732 vs 0.646), and slightly behind on
light; for XGBoost we see no consistent difference between the five methods.
`fft` and `ssa` are behind `none` for Isolation Forest and give no gain for XGBoost, so
the data gives no reason to use them. No method fixes the unseen-light failure, which
needs a different remedy than feature choice (for example a recalibrated threshold, or
including light in training).

`DEFAULT_METHOD` is currently `none` and is **not changed by this work**. If the default
should follow this evidence, `haar` is the supported choice when the model is Isolation
Forest; for XGBoost we see no consistent difference. That decision is the owner's. The
comment above `DEFAULT_METHOD` in `src/guardian_layer/preprocessing/preprocessor.py` now
cites these results and says the choice is open until the owner decides.

## 7. Acknowledgement

Data: Intel Berkeley Research Lab, https://db.csail.mit.edu/labdata/labdata.html
