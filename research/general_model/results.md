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
- Decoupling method: `haar` (the current `DEFAULT_METHOD`) and `none` (the method
  `research/decoupling/results.md` found marginally best). Both are reported.
- Three training setups, all scored on the same test set:
  - **one model, all types**: one model trained on all 4 types together.
  - **one model per type**: 4 models, each trained only on its own type and applied
    only to that type.
  - **unseen type** (leave-one-type-out): for each type, a model trained on the other
    3 types and tested on that unseen type. Rows are the 4 types' predictions
    combined, so the metrics cover the full test set.
- Two models:
  - Isolation Forest: unsupervised (`random_state=0`, contamination = anomaly share of
    its training data). Anomaly labels are used only to set the contamination.
  - `HistGradientBoostingClassifier` (scikit-learn, `random_state=0`, defaults):
    supervised gradient boosting trained on the anomaly labels. It stands in for the
    report's XGBoost (same algorithm family); chosen to avoid adding the `xgboost`
    package.
- Reproduce (everything is seeded):

  ```
  uv run python research/general_model/explore.py        # DEFAULT_METHOD = haar
  uv run python research/general_model/explore.py none
  ```

## 3. Results

Test set (seeds 4-5), output pasted verbatim.

```
decoupling method: haar

| | precision | recall | f1 | pr_auc | recall_out_of_range | recall_spoofed | recall_stuck | recall_duplicate | recall_replayed | recall_out_of_order | recall_packet_gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest: one model, all types | 0.935 | 0.931 | 0.933 | 0.959 | 1.000 | 1.000 | 0.789 | 1.000 | 1.000 | 1.000 | 0.947 |
| isolation_forest: one model per type | 0.947 | 0.931 | 0.939 | 0.965 | 1.000 | 1.000 | 0.789 | 1.000 | 1.000 | 1.000 | 0.947 |
| isolation_forest: unseen type | 0.908 | 0.935 | 0.921 | 0.962 | 1.000 | 1.000 | 0.803 | 1.000 | 1.000 | 1.000 | 0.947 |
| gradient_boosting: one model, all types | 1.000 | 0.927 | 0.962 | 0.981 | 1.000 | 1.000 | 0.831 | 1.000 | 1.000 | 1.000 | 0.737 |
| gradient_boosting: one model per type | 0.941 | 0.552 | 0.696 | 0.716 | 1.000 | 1.000 | 0.521 | 0.077 | 0.818 | 0.000 | 0.105 |
| gradient_boosting: unseen type | 1.000 | 0.927 | 0.962 | 0.981 | 1.000 | 1.000 | 0.831 | 1.000 | 1.000 | 1.000 | 0.737 |
```

```
decoupling method: none

| | precision | recall | f1 | pr_auc | recall_out_of_range | recall_spoofed | recall_stuck | recall_duplicate | recall_replayed | recall_out_of_order | recall_packet_gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest: one model, all types | 0.952 | 0.940 | 0.946 | 0.966 | 1.000 | 1.000 | 0.817 | 1.000 | 1.000 | 1.000 | 0.947 |
| isolation_forest: one model per type | 0.940 | 0.884 | 0.911 | 0.953 | 1.000 | 1.000 | 0.732 | 0.769 | 1.000 | 1.000 | 0.895 |
| isolation_forest: unseen type | 0.858 | 0.935 | 0.895 | 0.958 | 1.000 | 1.000 | 0.803 | 1.000 | 1.000 | 1.000 | 0.947 |
| gradient_boosting: one model, all types | 0.995 | 0.931 | 0.962 | 0.979 | 1.000 | 1.000 | 0.845 | 1.000 | 1.000 | 1.000 | 0.737 |
| gradient_boosting: one model per type | 0.892 | 0.569 | 0.695 | 0.717 | 1.000 | 1.000 | 0.577 | 0.077 | 0.795 | 0.042 | 0.158 |
| gradient_boosting: unseen type | 0.995 | 0.927 | 0.960 | 0.979 | 1.000 | 1.000 | 0.831 | 1.000 | 1.000 | 1.000 | 0.737 |
```

Cross-check: the two `isolation_forest: one model, all types` rows reproduce the
`haar` and `none` rows of `research/decoupling/results.md` (F1 0.933 and 0.946).

## 4. Argument

1. **One model does not lose accuracy against per-type models: with Isolation
   Forest it is within noise or better.** With `haar`, per-type is slightly better (F1 0.939 vs
   0.933, PR-AUC 0.965 vs 0.959), a gap within the noise of this test set. With
   `none`, the single model is better (F1 0.946 vs 0.911; per-type loses recall on
   `duplicate` 0.769 and `stuck` 0.732). The sign of the gap flips between the two
   methods, so there is no evidence here that per-type models help. Per-type models
   also mean four models to train, version and monitor instead of one.
2. **Per-type gradient boosting collapses (F1 0.696 and 0.695), but this looks like a
   data-size effect, not a type effect.** Each per-type training set has 78 to 97
   anomalous windows spread over 7 kinds, so each kind has 6 to 21 examples per type
   (counted from the same training data). Per-type recall for rare kinds is poor:
   `duplicate` 0.077, `out_of_order` 0.000 and `packet_gap` 0.105 with `haar`.
   Inference, checked once outside the script: with `none` and
   `min_samples_leaf=5` instead of the default 20, per-type gradient boosting
   reaches F1 0.936 (precision 0.990, recall 0.888, PR-AUC 0.969). That check
   is not part of `explore.py`, was run once, and was not tuned further. The
   practical reading: a per-type supervised model needs enough labelled anomalies
   of each kind per type; a pooled model gets 4x as many.
3. **Generalization to an unseen type is good on this data.** Isolation Forest
   trained without the tested type scores F1 0.921 (`haar`) and 0.895 (`none`) vs
   0.933 and 0.946 when all types are in training: a loss of 0.012 and 0.051,
   mostly precision (0.908 and 0.858; recall stays at 0.935). Gradient boosting loses
   0.000 (`haar`) and 0.002 (`none`). In this setup each model learns from only 3 types, so
   part of any loss is simply less training data. What the
   normalized features buy: `normalize` in `features.py` scales values to 0-1 inside
   the sensor's range, so °C, cm and mm/h become the same kind of number. That is the
   likely reason a model can score a type it never saw. Under `haar` the unseen-type
   F1 is higher than under `none` (0.921 vs 0.895); one pair of runs cannot say whether
   the wavelet features help transfer.
4. **Supervised vs unsupervised.** Gradient boosting has the best F1 (0.962 for both
   methods), the best precision (1.000 / 0.995) and PR-AUC (0.981 / 0.979), and does
   not depend on the decoupling method here. It is also worse on `packet_gap`
   (0.737 vs 0.947 for Isolation Forest; with 19 such test windows, about 5 are
   missed, inference from the recall). On `stuck`, the hardest kind, it is slightly
   better (0.831-0.845 vs 0.789-0.817). The cost is labels: it needs labelled
   anomalies of every kind, which real deployments rarely have, and it can only
   recognise kinds it was trained on. Isolation Forest needs no labels, only
   mostly-normal data and a contamination estimate, and still reaches F1 0.93-0.95.
   Here the labels are synthetic and rule-style, so the supervised advantage is
   probably larger than it would be on real data.
5. **Reading of the evidence.** A single model for all types is justified: it matches
   or beats per-type models and generalizes to an unseen type. Train it on pooled,
   range-normalized features. Start with unsupervised Isolation Forest (no labels);
   add a supervised model once labelled incidents exist, ideally as a second stage
   next to the unsupervised one.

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
  - Worth trying when real data exists and the current features plateau, especially
    on the kinds the base features cannot see (`stuck` and `spoofed` look hardest
    here), and when a GPU or a latency budget allows it.
- **Self-supervised pretraining**: an autoencoder or masked-reconstruction model
  trained on unlabelled normal telemetry; anomaly = high reconstruction error.
  - Adds: learns normal behaviour from raw windows with no labels, so it can flag
    anomaly kinds nobody listed; one model for all types if inputs are normalized.
  - Costs: a training pipeline and a deep-learning dependency (a small model could
    be much lighter than a foundation model), tuning of model size and threshold,
    and monitoring for drift. Per-window inference is likely cheap for a small model
    (to be measured).
  - Worth trying when there is a large archive of real unlabelled telemetry, and
    when Isolation Forest on hand-built features stops improving or misses subtle
    deviations.

## 6. Caveats

- Synthetic sine-wave data: the 4 types differ only in range, unit and noise (a
  fixed fraction of the range), so after normalization they are close to copies of
  each other. That makes cross-type transfer much easier than it may be on real
  sensors. Recheck on real data.
- Two test seeds (2360 sensor-windows, 232 anomalous); per-kind counts are small
  (the decoupling results list 19 to 71 per kind), so differences of a few points
  are within the noise of this test set. No significance test was run.
- One seed per model (`random_state=0`), no repeated runs, no hyperparameter tuning
  (the single `min_samples_leaf` check in point 2 aside).
- "Unseen type" has one fewer type in training, so it mixes the effect of an unseen
  type with the effect of less data.
- Labels mark every window containing an anomalous line, so rule-style anomalies
  (range, ordering, gaps) dominate the metrics.
