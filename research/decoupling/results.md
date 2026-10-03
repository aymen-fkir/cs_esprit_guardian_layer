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
  about 10% of sensor-windows are anomalous: 349 of 3540 in the training set (9.9%),
  232 of 2360 in the test set (9.8%).
- Windows: 20 s, sliding by 10 s. A sensor-window is anomalous if any of its lines is.
- Model: the same Isolation Forest for every method (contamination = anomaly share of
  the training set). Only the decoupling features differ. The features are built once
  per method; the forest is then fit 5 times (`random_state` 0-4) and every cell is
  the mean ± sample sd over those 5 fits. The sd measures the model's own randomness
  only, not the sampling noise of the test set.
- Replayed messages (packet_order far behind) are counted in `replay_count` but kept
  out of the value series, so replay detection rests on that counter.
- Reproduce: `uv run python research/decoupling/compare.py`
  (everything is seeded; only `ms_per_window` varies between runs).

## 3. Results

Test set (seeds 4-5), output pasted verbatim:

```
| | precision | recall | f1 | pr_auc | recall_out_of_range | recall_spoofed | recall_stuck | recall_duplicate | recall_replayed | recall_out_of_order | recall_packet_gap | ms_per_window |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.945 ± 0.015 | 0.925 ± 0.013 | 0.935 ± 0.012 | 0.964 ± 0.006 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.789 ± 0.028 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.874 ± 0.103 | 1.821 |
| fft | 0.584 ± 0.040 | 0.569 ± 0.047 | 0.576 ± 0.043 | 0.704 ± 0.033 | 1.000 ± 0.000 | 0.855 ± 0.126 | 0.510 ± 0.141 | 0.446 ± 0.089 | 0.286 ± 0.067 | 0.542 ± 0.210 | 0.726 ± 0.058 | 2.412 |
| haar | 0.925 ± 0.010 | 0.903 ± 0.012 | 0.914 ± 0.010 | 0.953 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.749 ± 0.034 | 0.992 ± 0.017 | 0.927 ± 0.100 | 1.000 ± 0.000 | 0.926 ± 0.047 | 2.372 |
```

Anomalous sensor-windows per kind in the test set (a window can carry more than one
kind): stuck 71, replayed 44, out_of_range 36, duplicate 26, out_of_order 24,
spoofed 22, packet_gap 19. Counted with a one-off snippet over the labels returned by
`research.common.feature_matrix` (not a committed script).

## 4. Argument

1. **`fft` should not be used.** It is far behind on every overall metric
   (F1 0.576 ± 0.043 vs 0.914 ± 0.010 for `haar` and 0.935 ± 0.012 for `none`;
   PR-AUC 0.704 ± 0.033 vs 0.953 ± 0.005 and 0.964 ± 0.006), the gaps are many times
   the seed sd, and it loses recall on almost every kind: `replayed` 0.286,
   `duplicate` 0.446, `stuck` 0.510, `out_of_order` 0.542, `packet_gap` 0.726,
   `spoofed` 0.855 (the other two methods: 0.749-1.000).
2. **Why `fft` loses.** Measured on the training sensor-windows (one-off snippet over
   `feature_matrix(TRAIN_SEEDS, ...)`, split by label): on normal windows the fft
   energy shares are scale-free and noisy, with std 0.10-0.21 (`fft_mid` 0.102 to
   `fft_peak` 0.211), so normal windows are spread across their whole range. The haar
   energies of normal windows sit near zero (std 5e-5 to 3e-4; `haar_d1_max_abs`
   std 5e-3) and jump only on anomalies (std 1.3e-2 to 1.5e-2 on anomalous windows).
   Isolation Forest splits on a randomly chosen feature; with `fft`, 4 of 19 features
   are wide, noisy dimensions where anomalies do not stand out, so many splits are
   spent separating normal windows from each other (inference from how Isolation
   Forest works, not measured). Part of the `fft` result is therefore Isolation
   Forest's sensitivity to irrelevant features, not a verdict on frequency
   decomposition itself.
3. **`haar` is close to `none` but slightly behind.** F1 0.914 ± 0.010 vs
   0.935 ± 0.012 (gap 0.021), PR-AUC 0.953 ± 0.005 vs 0.964 ± 0.006 (gap 0.011),
   precision 0.925 vs 0.945, recall 0.903 vs 0.925. The F1 and PR-AUC gaps are each
   about twice the seed sd, so it is not explained by model randomness alone, but it is small in
   absolute terms and this test set is small (232 anomalous windows), so a different
   draw of data could move it.
4. **Per kind, `haar` and `none` trade places.** Both reach 1.000 on `out_of_range`,
   `spoofed` and `out_of_order`. `none` is ahead on `stuck` (0.789 ± 0.028 vs
   0.749 ± 0.034) and `replayed` (1.000 vs 0.927 ± 0.100); `haar` is ahead on
   `packet_gap` (0.926 ± 0.047 vs 0.874 ± 0.103), within the large sd there.
   `stuck` is the hardest kind for every method.
5. **Cost** is not a deciding factor: all three are about 2 ms per 20 s window
   (1.821 / 2.412 / 2.372 ms for none / fft / haar; single run, timings vary).

Reading of the evidence: on this data no decoupling method improves on `none`.
`fft` clearly hurts. `haar` costs about 0.02 F1 and 0.01 PR-AUC against `none`.

## 5. Caveats

- The generator's normal signal is a pure sine wave plus independent noise. That
  favours simple statistics and gives frequency/wavelet features little to add.
  Signals with drift, multiple tones, bursts or sensor-specific textures may
  change the ranking. There will be no real data, so the way to test this is to
  improve the generator and rerun.
- The generator injects only 7 anomaly kinds (out_of_range, spoofed, stuck,
  duplicate, replayed, out_of_order, packet_gap), and simple features already catch
  each of them. The kinds decoupling is designed for — drift, noise increase,
  oscillation, slow-ramp spoofing — are not generated yet, so this comparison cannot
  show what decoupling adds on them.
- The test set is two data seeds (2360 sensor-windows, 232 anomalous), so per-kind
  counts are small (19 to 71). The ± values cover only the Isolation Forest seed;
  the noise from which data was generated is not measured and is likely larger.
- One Isolation Forest configuration; no hyperparameter tuning.
- The labels mark every window containing an anomalous line, so metrics reward
  catching rule-style anomalies (range, ordering, gaps) that the base features
  already expose directly.
- The z-score fallback (a cluster with no range at all) is never exercised: the
  generator's range-less sensor always borrows a range from its cluster (0
  sensor-windows with `has_range == 0` in train or test, same one-off snippet).
- `ms_per_window` is a single wall-clock measurement on one machine.

## 6. Recommendation for `DEFAULT_METHOD`

The evidence supports **not using `fft`**, and on this synthetic data it favours
`none` over `haar` by a small margin (F1 0.935 ± 0.012 vs 0.914 ± 0.010).

`DEFAULT_METHOD` is set to `none` for now. `haar` (the best decoupling method measured,
about 0.02 F1 behind `none`) and `fft` stay available through `Preprocessor(method)`.
Revisit after the generator produces the anomaly kinds decoupling targets (see
Caveats); if `haar` then wins, switching back is a one-word change.
