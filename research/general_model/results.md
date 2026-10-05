# One anomaly model for all sensor types: which model, and does it see real faults? (#9)

## 1. Question

**Short answer.**

- One pooled model for all three sensor types scores well on injected faults, but those
  faults are large and many are out of range, so a rule check before the model would
  catch them anyway (see Caveats): the scores flatter the models. XGBoost is best
  (F1 0.857 ± 0.010 and PR-AUC 0.948 with `haar`), then logistic regression, Isolation
  Forest and LOF (close to chance).
- Without labelled faults to train on, Isolation Forest with `haar` is the choice: it
  needs no labelled faults for the model itself (labels only set its contamination)
  (F1 0.657, PR-AUC 0.733; 0.521 and 0.615 with `none`).
- Real-fault check: no model flags more than 56.5 % of the real battery-fault windows;
  XGBoost flags 40.7 % with 2.2 % false alarms, Isolation Forest (`haar`) 55.8 % with
  4.4 % false alarms.

The review of PR #45 asked for one binary model, not one model per sensor type: it detects
a single thing, a sensor giving abnormal results (label 0 = data correct, 1 = data wrong),
and it is the **last resort** after deduplication and the rule checks. Which model fits
that role on real sensor data, and does it notice real faults it was never trained on?

## 2. Setup

- **Data, labels, split, seeds**: identical to `research/decoupling/results.md`. Intel
  Berkeley Research Lab data (52 motes with usable readings, Feb 28 - Apr 5 2004), three
  sensor types (temperature, humidity, light), time rescaled so one real reading (about
  31 s) becomes 1 s, non-overlapping 20 s windows. Faults of 6 kinds (`stuck`, `spike`,
  `drift`, `noise`, `oscillation`, `spoof`) are injected into a random 10 % of the
  sensor-windows without a real fault (label 1; packet problems are never labelled 1).
  First 70 % of the epoch range trains, the rest tests (only approximately by time, see
  the epoch caveat below): 234,618 training and 30,486 test
  sensor-windows (about 9.4 % and 9.0-9.3 % labelled 1; counted with a one-off snippet,
  see the decoupling file). 3 injection seeds (0-2).
- **Decoupling methods run**: `haar`, the winner of the decoupling results (`research/decoupling/results.md`) by their ranking rule, and
  `none`, the current `DEFAULT_METHOD`. Normalization is fixed (range scaling).
- **Models** (all untuned, trained on all three types together):
  - Isolation Forest: unsupervised; contamination = training positive share (this uses
    the labels); 5 model seeds.
  - LOF (local outlier factor, `novelty=True`): unsupervised; features standardized;
    fitted on a random subsample of 20,000 training rows (a different subsample per
    seed), contamination = positive share of the subsample; 5 model seeds.
  - XGBoost (`xgboost-cpu`): supervised, `scale_pos_weight` = negatives / positives,
    other settings default, 0.5 threshold; one run per injection seed.
  - Logistic regression: supervised, features standardized,
    `class_weight="balanced"`, 0.5 threshold; one run per injection seed.
- **Metrics** on the injected-fault test windows: precision, recall, F1, PR-AUC, and recall
  per fault kind. Cells are mean ± sample sd over the runs (15 for Isolation Forest and
  LOF, 3 for XGBoost and logistic regression).
- **Real-fault check**: the models above are trained as usual (real-fault windows are not
  in training), then score the **real-fault sensor-windows** (any period; 206,358 of the
  471,462 sensor-windows, 104,943 in the training period and 101,415 in the test period,
  counted with the one-off snippet). `real_faults_flagged` is the share of those windows
  predicted 1. `false_alarms` is the share of **normal test windows** (test period, no real
  fault, no injected fault) predicted 1.
- **Reproduce**:

  ```
  uv run python research/general_model/explore.py haar
  uv run python research/general_model/explore.py   # method none = DEFAULT_METHOD
  ```

  (several minutes each on 16 cores; everything is seeded). On Windows, printing "±" to a
  redirected file may need `PYTHONIOENCODING=utf-8`, for example (Git Bash syntax)
  `PYTHONIOENCODING=utf-8 uv run python research/general_model/explore.py haar > exp2_winner.txt`.

## 3. Results

Output of the two runs, pasted verbatim.

```
decoupling method: haar

## Injected faults, all types

| | precision | recall | f1 | pr_auc | recall_stuck | recall_spike | recall_drift | recall_noise | recall_oscillation | recall_spoof |
|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | 0.617 ± 0.051 | 0.704 ± 0.012 | 0.657 ± 0.030 | 0.733 ± 0.018 | 0.018 ± 0.012 | 0.996 ± 0.002 | 0.648 ± 0.053 | 0.981 ± 0.012 | 1.000 ± 0.001 | 0.362 ± 0.043 |
| lof | 0.111 ± 0.004 | 0.265 ± 0.007 | 0.156 ± 0.005 | 0.106 ± 0.003 | 0.194 ± 0.023 | 0.366 ± 0.023 | 0.265 ± 0.019 | 0.281 ± 0.021 | 0.260 ± 0.013 | 0.199 ± 0.019 |
| xgboost | 0.807 ± 0.017 | 0.915 ± 0.010 | 0.857 ± 0.010 | 0.948 ± 0.005 | 0.447 ± 0.037 | 0.995 ± 0.003 | 0.997 ± 0.003 | 0.986 ± 0.011 | 0.999 ± 0.002 | 0.924 ± 0.021 |
| logistic_regression | 0.798 ± 0.032 | 0.701 ± 0.010 | 0.746 ± 0.010 | 0.751 ± 0.011 | 0.028 ± 0.012 | 0.995 ± 0.005 | 0.964 ± 0.008 | 0.993 ± 0.004 | 1.000 ± 0.000 | 0.021 ± 0.000 |

## Real battery faults

| | real_faults_flagged | false_alarms |
|---|---|---|
| isolation_forest | 0.558 ± 0.012 | 0.044 ± 0.010 |
| lof | 0.443 ± 0.015 | 0.213 ± 0.006 |
| xgboost | 0.407 ± 0.002 | 0.022 ± 0.003 |
| logistic_regression | 0.499 ± 0.002 | 0.018 ± 0.004 |
```

```
decoupling method: none

## Injected faults, all types

| | precision | recall | f1 | pr_auc | recall_stuck | recall_spike | recall_drift | recall_noise | recall_oscillation | recall_spoof |
|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | 0.431 ± 0.022 | 0.657 ± 0.015 | 0.521 ± 0.018 | 0.615 ± 0.023 | 0.058 ± 0.014 | 0.986 ± 0.010 | 0.541 ± 0.028 | 0.866 ± 0.024 | 0.876 ± 0.037 | 0.422 ± 0.032 |
| lof | 0.104 ± 0.004 | 0.252 ± 0.006 | 0.147 ± 0.004 | 0.100 ± 0.003 | 0.200 ± 0.023 | 0.322 ± 0.019 | 0.262 ± 0.018 | 0.261 ± 0.015 | 0.246 ± 0.016 | 0.201 ± 0.018 |
| xgboost | 0.801 ± 0.022 | 0.915 ± 0.010 | 0.854 ± 0.010 | 0.946 ± 0.005 | 0.436 ± 0.031 | 0.993 ± 0.005 | 1.000 ± 0.000 | 0.987 ± 0.012 | 0.999 ± 0.001 | 0.930 ± 0.021 |
| logistic_regression | 0.808 ± 0.043 | 0.694 ± 0.011 | 0.746 ± 0.016 | 0.752 ± 0.010 | 0.022 ± 0.011 | 0.998 ± 0.002 | 0.923 ± 0.009 | 0.994 ± 0.005 | 1.000 ± 0.000 | 0.019 ± 0.001 |

## Real battery faults

| | real_faults_flagged | false_alarms |
|---|---|---|
| isolation_forest | 0.565 ± 0.010 | 0.087 ± 0.007 |
| lof | 0.457 ± 0.016 | 0.216 ± 0.007 |
| xgboost | 0.407 ± 0.003 | 0.023 ± 0.004 |
| logistic_regression | 0.505 ± 0.003 | 0.017 ± 0.005 |
```

Cross-check: the injected-fault rows for Isolation Forest and XGBoost reproduce the
"all types" rows of `research/decoupling/results.md` (for example `haar` Isolation Forest
F1 0.657 ± 0.030, PR-AUC 0.733 ± 0.018; `none` XGBoost F1 0.854 ± 0.010).

## 4. Argument

1. **XGBoost is the best model on injected faults.** F1 0.857 ± 0.010 (`haar`) and
   0.854 ± 0.010 (`none`), PR-AUC 0.948 and 0.946, precision about 0.80 and recall
   0.915. The next best, logistic regression, has F1 0.746 and PR-AUC 0.751-0.752 for
   both methods; Isolation Forest has F1 0.657 and PR-AUC 0.733 with `haar` (0.521 and
   0.615 with `none`). LOF is poor: PR-AUC 0.106 and 0.100 is close to the share of
   positives in the test windows (about 9 %), i.e. its ranking is barely better than
   chance, and it raises false alarms on 21 % of normal windows. It was not tuned (neighbour
   count) and is fitted on a subsample, so this says "not worth it with default settings
   here", not "LOF cannot work".
2. **Which kinds each model misses.** XGBoost catches every kind at 0.92 recall or more
   except `stuck` (0.447 / 0.436). Logistic regression, a linear model, misses `stuck`
   (0.028 / 0.022) and `spoof` (0.021 / 0.019) almost completely; the other four kinds
   are at 0.92 or more. Isolation Forest misses `stuck` (0.018 `haar`, 0.058 `none`) and
   is weak on `spoof` (0.362, 0.422) and `drift` (0.648, 0.541).
3. **Decoupling matters for Isolation Forest only.** `haar` against `none` raises
   Isolation Forest F1 from 0.521 to 0.657 and PR-AUC from 0.615 to 0.733. For XGBoost
   (F1 0.857 vs 0.854, sd 0.010) and logistic regression (F1 0.746 vs 0.746) the two
   methods are within the noise of these runs; LOF is near chance with both.
4. **Supervised vs unsupervised.** XGBoost and logistic regression need labelled faults,
   which real deployments rarely have, and they can only recognise fault shapes in their
   training labels. Isolation Forest needs no labels for the model itself (here its
   contamination is still taken from the labels; a real deployment has to estimate it).
   The trade-off shows in the decoupling results (`research/decoupling/results.md`): on a sensor type not seen in training XGBoost's
   F1 falls to 0.40-0.44 (PR-AUC about 0.77) and Isolation Forest's to 0.30-0.50
   depending on the method, so neither is safe on a new type without a threshold check.
5. **What the real-fault check shows.** The models never saw these windows, and none
   of them flags even 60 % of them.

   | model (`haar` / `none`) | real faults flagged | false alarms |
   |---|---|---|
   | Isolation Forest | 0.558 ± 0.012 / 0.565 ± 0.010 | 0.044 ± 0.010 / 0.087 ± 0.007 |
   | LOF | 0.443 ± 0.015 / 0.457 ± 0.016 | 0.213 ± 0.006 / 0.216 ± 0.007 |
   | XGBoost | 0.407 ± 0.002 / 0.407 ± 0.003 | 0.022 ± 0.003 / 0.023 ± 0.004 |
   | Logistic regression | 0.499 ± 0.002 / 0.505 ± 0.003 | 0.018 ± 0.004 / 0.017 ± 0.005 |

   (restated from the output above.) The best injected-fault model, XGBoost, flags 40.7 %
   of the real faults with 2.2 % false alarms. Isolation Forest, which needs no labels for the
   model itself (only for the contamination setting), flags more (55.8 % with `haar`) at about twice the false alarms (4.4 %); with
   `haar` its false alarms are about half those with `none` (0.044 vs 0.087) at the same
   flagged share, so `haar` is the better partner for it. A reading consistent with this
   (not proven): XGBoost learned the shapes we injected, while real battery faults look
   different, and an unsupervised model flags "unlike normal" without needing the shape.
   This was not measured. We also did not split the real-fault windows by what makes them
   faulty (an impossible value, or only low voltage with plausible values), so we cannot
   say which of them the models miss; windows with only low voltage may look normal in
   the three values the model sees. LOF flags 44.3 % (`haar`) and 45.7 % (`none`) of the
   real faults but also 21.3 % and 21.6 % of normal windows, about ten times XGBoost's
   false-alarm share, which fits its weak ranking on injected faults (PR-AUC 0.106 and
   0.100): it catches more real faults than XGBoost only by alarming on far more normal
   windows.
6. **Reading of the evidence.** For injected faults with labels available, XGBoost is the
   clear choice; when no labelled faults are available for the model, Isolation Forest with
   `haar`. Neither covers real battery faults well on its own (41 % and 56 % flagged).
   Part of the real-fault windows are impossible values: 88,677 of the 206,358 real-fault
   sensor-windows (43.0 %) contain an out-of-range value of their own type (measured
   separately with a one-off script). A range rule before the model would remove those,
   which fits the model being the last resort. The flagged share was not computed per
   group (that would need a rerun). A second stage that combines an unsupervised and a
   supervised model is a possible design; it was not tested here.

## 5. Next steps not run here

None of these is implemented or measured. The costs are rough reasoning, not benchmarks.

- **Time-series foundation models** (Chronos, TimesFM, MOMENT), as feature extractors
  (an embedding per window fed to Isolation Forest) or as zero-shot detectors (forecast
  error as the anomaly score).
  - Adds: pretrained on many series, so less per-type tuning; may catch temporal patterns
    the hand-built features miss (`stuck`, slow `drift`).
  - Costs: a deep-learning dependency and model weights, more compute per window than the
    current features (to be measured), harder to explain.
  - Worth trying when the current features plateau, especially for `stuck`, and when a GPU
    or latency budget allows.
- **Self-supervised pretraining**: an autoencoder or masked-reconstruction model trained
  on unlabelled normal windows; anomaly = high reconstruction error.
  - Adds: learns normal behaviour without labels, so it can flag fault kinds nobody
    listed; one model for all types when inputs are normalized.
  - Costs: a training pipeline, a deep-learning dependency (a small model is much lighter
    than a foundation model), tuning of model size and threshold, drift monitoring.
  - Worth trying when there is a large archive of unlabelled normal telemetry and
    Isolation Forest on the hand-built features stops improving. The Intel Lab data
    (more than 2 million readings) could be used to try it.

## 6. Caveats

- **Time rescaling**: real readings are 31 s apart, treated as 1 s apart; a 20 s window
  covers about 10 minutes of real time.
- **Injected faults are designed by us**; their shapes and sizes set what each model can
  learn, especially the supervised ones, which see the same fault shapes in training and
  test.
- **Injected faults are large.** Measured separately with a one-off script: the "spread"
  that sizes them is each type's global std of normal training values (3.42 C, 6.28 %,
  527 lux), 70-200 times the median within-window std (0.031 C, 0.086 %, 2.6 lux). With
  injection seed 0, 35.9 % of injected windows contain a value outside the type's range,
  which the rule checks before the model would already catch (light: 96-100 % for every
  kind except `stuck`; temperature spikes 749 of 1417; humidity spikes 620 of 1423). So
  "works on injected faults" is flattering, and it helps explain the near-1.0 recall on
  an unseen light type in the decoupling file. Proper fix, not done: size faults by
  within-window spread, or score only in-range injected windows.
- **The epoch is not a shared clock.** Measured separately with a one-off script from the
  raw file's date and time columns: motes restart their epoch counters, so one 20-epoch
  window mixes calendar times. About 14.0 % of readings are more than 7 days from the
  median time of their window. Training readings span days 0.2-28 after Feb 28 and test
  readings days 16-34 (p1-p99), and 15.9 % of the training readings are dated after the
  test median. So the "split by time" is only approximate, and spatial deltas sometimes
  compare readings from different weeks. All methods see the same windows, so the ranking
  probably holds (inference). Proper fix, not done: build the rescaled index and the split
  from the real timestamp.
- **One dataset, one indoor lab, three sensor types.**
- **Default hyperparameters** for every model, no tuning. LOF is fitted on a 20,000-row
  subsample, so it sees under 10 % of the training rows.
- **Real-fault windows are not labelled by kind.** The rule that finds them (voltage below
  2.4 V or an impossible value) uses voltage, which the model never sees, so some of them
  may look normal in the three values the model does see.
- **The ± values cover injection and model seeds only**, not other data; no significance
  test was run, so "within the noise" means a difference smaller than the sd. For the
  real-fault check the injection seed changes only the training labels, since the
  real-fault windows are fixed, so those sds are small.
- **After setting aside real-fault windows the test period is thin**: about 30,000 test
  sensor-windows, about 10,000 per type, because batteries die late and many test-period
  windows are real faults (101,415 of 131,901 test-period sensor-windows, 76.9 %).
- **Real-fault readings of one mote still enter the spatial deltas of the clean motes in
  the same window.**
- **Unseen-type numbers** (quoted from the decoupling file) pool the three held-out types
  with seed variation, so their sds mostly reflect differences between types.
- The threshold of XGBoost and logistic regression is the default 0.5; false alarms and
  flagged shares depend on it and on Isolation Forest's contamination setting.

## 7. Acknowledgement

Data: Intel Berkeley Research Lab, https://db.csail.mit.edu/labdata/labdata.html
