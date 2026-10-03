# Signal decoupling: which method for the anomaly features? (#9)

## 1. Question

The #9 "signal decoupling" step decomposes each sensor's raw signal into components.
Which method (`none`, `fft`, `haar`) gives the best anomaly features for one general
model across all sensor types?

- `none`: no decoupling, only the base statistical, ordering and spatial features.
- `fft`: base features plus `fft_low`, `fft_mid`, `fft_high`, `fft_peak`.
- `haar`: base features plus `haar_d1_energy`, `haar_d2_energy`, `haar_d3_energy`, `haar_d1_max_abs`.

## 2. Setup

- Data: the synthetic generator (`mocks/telemetry_generator.py`), 20 sensors x 600 s
  per seed. Seeds 1-3 train, seeds 4-5 test.
- `ANOMALY_RATE = 0.005`. The generator default (0.05 per reading) makes about 68% of
  20 s sensor-windows contain an anomaly, so "anomaly" becomes the majority class and
  Isolation Forest rejects the contamination value (it must be <= 0.5). At 0.005
  about 10% of sensor-windows are anomalous (232 of 2360 in the test set).
- Windows: 20 s, sliding by 10 s. A sensor-window is anomalous if any of its lines is.
- Model: the same Isolation Forest for every method (`random_state=0`,
  contamination = anomaly share of the training set). Only the decoupling features differ.
- Reproduce: `uv run python research/decoupling/compare.py`
  (everything is seeded; only `ms_per_window` varies between runs).

## 3. Results

Test set (seeds 4-5), output pasted verbatim:

```
| | precision | recall | f1 | pr_auc | recall_out_of_range | recall_spoofed | recall_stuck | recall_duplicate | recall_replayed | recall_out_of_order | recall_packet_gap | ms_per_window |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.952 | 0.940 | 0.946 | 0.966 | 1.000 | 1.000 | 0.817 | 1.000 | 1.000 | 1.000 | 0.947 | 1.782 |
| fft | 0.715 | 0.746 | 0.730 | 0.837 | 1.000 | 0.727 | 0.620 | 0.538 | 1.000 | 0.667 | 0.684 | 2.564 |
| haar | 0.935 | 0.931 | 0.933 | 0.959 | 1.000 | 1.000 | 0.789 | 1.000 | 1.000 | 1.000 | 0.947 | 2.321 |
```

Anomalous sensor-windows per kind in the test set (counted from the same data; a
window can carry more than one kind): stuck 71, replayed 44, out_of_range 36,
duplicate 26, out_of_order 24, spoofed 22, packet_gap 19.

## 4. Argument

1. **Decoupling does not beat `none` on this data.** `none` has the best F1 (0.946),
   PR-AUC (0.966) and precision (0.952), and is the cheapest (1.782 ms/window).
   `haar` is close behind (F1 0.933, PR-AUC 0.959, 2.321 ms/window).
2. **`haar` is clearly better than `fft`.** F1 0.933 vs 0.730 and PR-AUC 0.959 vs
   0.837. `fft` is also slower than `none` (2.564 vs 1.782 ms/window) and loses
   recall on exactly the kinds the model must catch: `spoofed` 0.727 (haar and none
   1.000), `stuck` 0.620 (haar 0.789, none 0.817), plus `duplicate` 0.538 and
   `out_of_order` 0.667 (both 1.000 for the other two).
3. **Per-kind recall of `haar` matches `none` except `stuck`.** Both reach 1.000 on
   `out_of_range`, `spoofed`, `duplicate`, `replayed`, `out_of_order` and 0.947 on
   `packet_gap`. `stuck` is the hardest kind for every method (none 0.817, haar
   0.789, fft 0.620).
4. **The `none` vs `haar` gap is small.** F1 differs by 0.013 and PR-AUC by 0.007.
   With 71 stuck windows, the 0.028 `stuck` recall gap is about 2 windows (inference
   from 0.817 and 0.789 times 71, not a separately measured count). This data cannot
   separate the two reliably.
5. **Cost** is not a deciding factor: all three are a few ms per 20 s window
   (single run, timings vary).

Reading of the evidence: `fft` should not be the default. Between `none` and `haar`
the data favours `none` slightly, and nothing in this run shows a benefit from the
extra decoupling features.

## 5. Caveats

- The generator's normal signal is a pure sine wave plus independent noise. That
  favours simple statistics and gives frequency/wavelet features little to add.
  Real sensors with drift, multiple tones, bursts or sensor-specific textures may
  change the ranking. Recheck on real sensor data before the choice is final.
- The test set is two seeds (2360 sensor-windows, 232 anomalous), so per-kind counts
  are small (19 to 71) and recall differences of a few points are within noise.
- One Isolation Forest configuration and one seed (`random_state=0`) were used; no
  hyperparameter tuning or repeated runs.
- The labels mark every window containing an anomalous line, so metrics reward
  catching rule-style anomalies (range, ordering, gaps) that the base features
  already expose directly.
- `ms_per_window` is a single wall-clock measurement on one machine.

## 6. Recommendation for `DEFAULT_METHOD`

The evidence supports **not using `fft`**. On this synthetic data `none` scores
marginally highest and `haar` is statistically indistinguishable from it
(F1 0.946 vs 0.933).

- If the choice must follow this data alone: `none`.
- If the #9 requirement for a decoupling step stands (or real data is expected to
  have richer structure than a sine wave), keep `haar`: it is the only decoupling
  method that does not lose accuracy here.

`DEFAULT_METHOD` is not changed in code; the decision is the user's.
