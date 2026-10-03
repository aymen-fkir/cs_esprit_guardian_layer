# One anomaly model for all sensor types: can it work, and how to train it? (#9)

## 1. Question

The lead asked for a "general purpose model": ONE model that serves all sensor types
instead of one model per type. Can one model do that without losing accuracy, and
what is the best way to train it?

## 2. Setup

- Data and windows: identical to `research/decoupling/results.md` (synthetic generator,
  20 sensors x 600 s per seed, `ANOMALY_RATE = 0.005`, 20 s windows sliding by 10 s,
  seeds 1-3 train, seeds 4-5 test). The generator has 4 sensor types (rainfall,
  temperature, traffic_flow, water_level).
  Train: 3540 sensor-windows (349 anomalous). Test: 2360 (232 anomalous).
- Decoupling method: `haar` and `none` (now the `DEFAULT_METHOD`; the method
  `research/decoupling/results.md` found slightly ahead). Both are reported.
- Three training setups, all scored on the same test set:
  - **one model, all types**: one model trained on all 4 types together.
  - **one model per type**: 4 models, each trained only on its own type and applied
    only to that type.
  - **unseen type** (leave-one-type-out): for each type, a model trained on the other
    3 types and tested on that unseen type. Rows are the 4 types' predictions
    combined, so the metrics cover the full test set.
- Two models:
  - Isolation Forest: unsupervised (contamination = anomaly share of its training
    data). Anomaly labels are used only to set the contamination. Fit 5 times
    (`random_state` 0-4); its cells are mean ± sample sd over those 5 fits. The sd
    covers the model's randomness only, not the sampling noise of the test set.
  - `HistGradientBoostingClassifier` (scikit-learn, `random_state=0`, defaults):
    supervised gradient boosting trained on the anomaly labels. It stands in for the
    report's XGBoost (same algorithm family); chosen to avoid adding the `xgboost`
    package. Its rows are a single run: at these data sizes it does no early
    stopping (scikit-learn enables it only above 10 000 samples), so it is
    deterministic; `random_state` 0 and 1 gave identical scores (checked once with
    a one-off snippet, not a committed script).
- Reproduce (everything is seeded):

  ```
  uv run python research/general_model/explore.py haar
  uv run python research/general_model/explore.py none   # = DEFAULT_METHOD
  ```

## 3. Results

Test set (seeds 4-5), output pasted verbatim.

```
decoupling method: haar

| | precision | recall | f1 | pr_auc | recall_out_of_range | recall_spoofed | recall_stuck | recall_duplicate | recall_replayed | recall_out_of_order | recall_packet_gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest: one model, all types | 0.925 ± 0.010 | 0.903 ± 0.012 | 0.914 ± 0.010 | 0.953 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.749 ± 0.034 | 0.992 ± 0.017 | 0.927 ± 0.100 | 1.000 ± 0.000 | 0.926 ± 0.047 |
| isolation_forest: one model per type | 0.919 ± 0.015 | 0.894 ± 0.026 | 0.906 ± 0.020 | 0.949 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.763 ± 0.027 | 0.931 ± 0.083 | 0.927 ± 0.078 | 0.967 ± 0.075 | 0.895 ± 0.064 |
| isolation_forest: unseen type | 0.838 ± 0.032 | 0.928 ± 0.009 | 0.880 ± 0.017 | 0.946 ± 0.012 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.792 ± 0.027 | 1.000 ± 0.000 | 0.977 ± 0.028 | 1.000 ± 0.000 | 0.947 ± 0.000 |
| gradient_boosting: one model, all types | 1.000 | 0.927 | 0.962 | 0.978 | 1.000 | 1.000 | 0.831 | 1.000 | 1.000 | 1.000 | 0.737 |
| gradient_boosting: one model per type | 0.893 | 0.397 | 0.549 | 0.556 | 1.000 | 1.000 | 0.493 | 0.038 | 0.000 | 0.000 | 0.000 |
| gradient_boosting: unseen type | 1.000 | 0.918 | 0.957 | 0.981 | 1.000 | 1.000 | 0.803 | 1.000 | 1.000 | 1.000 | 0.737 |
```

```
decoupling method: none

| | precision | recall | f1 | pr_auc | recall_out_of_range | recall_spoofed | recall_stuck | recall_duplicate | recall_replayed | recall_out_of_order | recall_packet_gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest: one model, all types | 0.945 ± 0.015 | 0.925 ± 0.013 | 0.935 ± 0.012 | 0.964 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.789 ± 0.028 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.874 ± 0.103 |
| isolation_forest: one model per type | 0.941 ± 0.012 | 0.891 ± 0.020 | 0.915 ± 0.011 | 0.955 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.738 ± 0.021 | 0.908 ± 0.097 | 0.959 ± 0.067 | 1.000 ± 0.000 | 0.874 ± 0.080 |
| isolation_forest: unseen type | 0.866 ± 0.036 | 0.941 ± 0.005 | 0.902 ± 0.021 | 0.954 ± 0.011 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.823 ± 0.013 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.937 ± 0.024 |
| gradient_boosting: one model, all types | 1.000 | 0.927 | 0.962 | 0.977 | 1.000 | 1.000 | 0.831 | 1.000 | 1.000 | 1.000 | 0.737 |
| gradient_boosting: one model per type | 0.821 | 0.397 | 0.535 | 0.554 | 1.000 | 1.000 | 0.493 | 0.000 | 0.000 | 0.042 | 0.053 |
| gradient_boosting: unseen type | 1.000 | 0.918 | 0.957 | 0.979 | 1.000 | 1.000 | 0.803 | 1.000 | 1.000 | 1.000 | 0.737 |
```

Cross-check: the two `isolation_forest: one model, all types` rows reproduce the
`haar` and `none` rows of `research/decoupling/results.md` (F1 0.914 ± 0.010 and
0.935 ± 0.012).

PR-AUC of the "one model per type" and "unseen type" rows pools the scores of 4
separately trained models, which are not on a common scale; read those PR-AUC values
as approximate. Precision, recall and F1 use each model's own threshold and are not
affected.

## 4. Argument

1. **With Isolation Forest, per-type models are not better than one model.** With
   `haar`: F1 0.906 ± 0.020 per type vs 0.914 ± 0.010 for one model, within the seed
   sd. With `none`: 0.915 ± 0.011 per type vs 0.935 ± 0.012, one model ahead by
   0.020 (about two seed sd); per type loses recall (0.891 vs 0.925), mainly
   `stuck` (0.738 vs 0.789) and `duplicate` (0.908 ± 0.097 vs 1.000). So the data
   shows one model equal to (`haar`) or slightly better than (`none`) per-type
   models, and no case where per type helps. Per-type models also mean four models
   to train, version and monitor instead of one.
2. **Per-type gradient boosting collapses** (F1 0.549 with `haar`, 0.535 with
   `none`; recall 0.397 for both), with the rare kinds almost never caught
   (`haar`: `duplicate` 0.038, `replayed`, `out_of_order` and `packet_gap` 0.000).
   This is consistent with small-sample overfitting (or, with the default minimum
   leaf size of 20, too few examples per kind to form a leaf); it is not isolated
   from the type effect, since the per-type setup changes both. Each per-type
   training set has 78 to 97 anomalous windows spread over 7 kinds, 6 to 21
   examples per kind per type (counted with a one-off snippet over the labels from
   `feature_matrix`). The model is untuned; a looser leaf size may close part of
   the gap, which is not measured here. The practical reading: a per-type
   supervised model needs enough labelled anomalies of each kind per type; a pooled
   model gets about 4x as many.
3. **Unseen type: what the numbers show.** Isolation Forest trained without the
   tested type loses F1 0.034 with `haar` (0.914 to 0.880) and 0.033 with `none`
   (0.935 to 0.902). The loss is precision (0.925 to 0.838; 0.945 to 0.866); recall
   rises slightly (0.903 to 0.928; 0.925 to 0.941). Gradient boosting loses 0.005
   F1 with both methods (0.962 to 0.957; recall 0.927 to 0.918, `stuck` 0.831 to
   0.803). The near-match of the gradient-boosting rows was re-checked with a
   one-off snippet: the unseen-type models are genuinely different (scores differ
   by up to 0.98 on single windows), but only 2 of 2360 predictions differ from the
   all-types model. Each unseen-type model also learns from 3 types instead of 4, so
   part of any loss is less training data.
   **Hedge:** `normalize` scales values to 0-1 inside the sensor's range, and after
   that the 4 synthetic types are near-copies of each other: the same
   0.5 + 0.2·sin wave (period 300 s), the same noise (1% of the range), differing
   only in phase and a small per-sensor offset. Leave-one-type-out on this data
   therefore says little about how a model would handle a genuinely new type.
4. **Supervised vs unsupervised.** Gradient boosting has the best F1 (0.962 for both
   methods), precision 1.000 and PR-AUC 0.978 / 0.977, against 0.914 ± 0.010 /
   0.935 ± 0.012 F1 and 0.953 / 0.964 PR-AUC for one Isolation Forest (`haar` /
   `none`). It is worse on `packet_gap` (0.737 vs 0.926 ± 0.047 and 0.874 ± 0.103;
   with 19 such test windows, 0.737 is 5 missed, inference from the recall) and
   better on `stuck`, the hardest kind (0.831 vs 0.749 and 0.789). The cost is
   labels: it needs labelled anomalies of every kind, which real deployments rarely
   have, and it can only recognise kinds it was trained on. Isolation Forest needs
   no labels, only mostly-normal data and a contamination estimate. Here the labels
   are synthetic and rule-style, so the supervised advantage is probably larger than
   it would be on less rule-like anomalies.
5. **Reading of the evidence.** On this data one model for all types is at least as
   good as per-type models (Isolation Forest: equal within seed noise with `haar`,
   0.020 F1 ahead with `none`; gradient boosting: per type collapses). On an unseen
   synthetic type Isolation Forest loses about 0.03 F1 and gradient boosting 0.005,
   but the synthetic types are near-copies, so this is weak evidence about real new
   types. Suggested path: train one model on pooled, range-normalized features;
   start with unsupervised Isolation Forest (no labels); add a supervised model once
   labelled incidents exist, ideally as a second stage next to the unsupervised one.

## 5. Next steps not run here

None of these is implemented or measured. The costs are rough reasoning, not
benchmarks.

- **Time-series foundation models** (Chronos, TimesFM, MOMENT), as feature
  extractors (embedding per window fed to Isolation Forest) or as zero-shot
  detectors (forecast error as anomaly score).
  - Adds: pretrained on many series, so no per-type tuning; may catch temporal
    patterns the hand-built features miss (drift, multiple tones, bursts).
  - Costs: a deep-learning dependency (PyTorch plus the model weights, hundreds of
    MB), much more compute than the current few ms per window (likely tens to
    hundreds of ms per window on CPU, to be measured), harder to explain.
  - Worth trying once the generator is richer and the current features plateau, especially
    on the kinds the base features cannot see (`stuck` looks hardest here), and
    when a GPU or a latency budget allows it.
- **Self-supervised pretraining**: an autoencoder or masked-reconstruction model
  trained on unlabelled normal telemetry; anomaly = high reconstruction error.
  - Adds: learns normal behaviour from raw windows with no labels, so it can flag
    anomaly kinds nobody listed; one model for all types if inputs are normalized.
  - Costs: a training pipeline and a deep-learning dependency (a small model could
    be much lighter than a foundation model), tuning of model size and threshold,
    and monitoring for drift. Per-window inference is likely cheap for a small model
    (to be measured).
  - Worth trying when there is a large archive of unlabelled (synthetic) telemetry, and
    when Isolation Forest on hand-built features stops improving or misses subtle
    deviations.

## 6. Caveats

- Synthetic sine-wave data: after normalization the 4 types are near-copies (see
  point 3). That makes cross-type transfer much easier than it may be on real
  sensors. There will be no real data; recheck after making the generator's types
  and anomalies more varied.
- Two test seeds (2360 sensor-windows, 232 anomalous); per-kind counts are small
  (the decoupling results list 19 to 71 per kind). The ± values cover only the
  Isolation Forest seed; the data-sampling noise is not measured and is likely
  larger. No significance test was run.
- No hyperparameter tuning for either model.
- "Unseen type" has one fewer type in training, so it mixes the effect of an unseen
  type with the effect of less data.
- Labels mark every window containing an anomalous line, so rule-style anomalies
  (range, ordering, gaps) dominate the metrics.
- The z-score fallback (a cluster with no range at all) is never exercised: the
  generator's range-less sensor always borrows a range from its cluster (0
  sensor-windows with `has_range == 0`, counted with the same one-off snippet).
