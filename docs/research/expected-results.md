# Expected results

This page rolls up the numbers already measured in `research/*/results.md`, the saved
`metrics.json` files and the root README into one definition of done. It does **not** replace
those pages — each figure links to its source. Research pages keep their verbatim output tables,
`mean ± sd` cells and caveats sections.

## 1. ML quality

| Metric | Budget / target | Achieved | Source |
|---|---|---|---|
| Short-window clean false alarms | ≤ 0.04 per reading | 0.0258 (test2), 0.0257 (test3); post-#128 ≈ 0.026 | [`research/short_window/results.md`](../../research/short_window/results.md), `ai/models_bin/.../metrics.json` |
| Short-window held-out PR-AUC | beat Intel-only 0.075 | 0.918 (1 s), 0.984 (100 ms) | same |
| Short-window recall (1 s, rate threshold) | — | 0.770 at 0.4% false alarms; combined with rules 0.951 | same |
| Long-window clean false alarms | ≤ 0.04 per sensor-day | **0.008** at 24 h (shipped setup ≈ 0.011); 6 h fails at 0.048 | [`research/long_window/results.md`](../../research/long_window/results.md) |
| Long-window PR-AUC | — | 0.947–0.951; +0.029 vs reuse-only, +0.826 vs Intel-only | same |
| Multiclass baseline | — | precision 0.4816, recall 0.9401, F1 0.6369, PR-AUC 0.8708 | `metrics.json`, [`research/general_model/results.md`](../../research/general_model/results.md) §7 |
| Static rules | 0 false alarms | catch 68.5% of value faults, only 6.4% of spoofs | [`research/evaluation/results.md`](../../research/evaluation/results.md) |
| False-alarm budget (README §9) | < 0.04 per sensor-day | 0.008 | root `README.md` |

Per-kind recall highlights: spike 0.928, stuck 0.853, oscillation 0.824, noise 0.073 at 1 s;
at 100 ms stuck 0.911, spike 0.924, noise 0.820. New long-window features move stuck recall
0.463 → 0.643 and drift 0.640 → 0.734.

## 2. Latency and throughput

| Measurement | Value | Source |
|---|---|---|
| 5,000-message burst — Postgres `transformed_windows` insert (`TWIN_MESSAGE_COUNT=5000`, `TWIN_RATE=0`) | 28.29 s → 4.02 s (**7.0× faster**) | current runtime; [Benchmarks](../testing/benchmarks.md) |
| 5,000-message burst — DLQ path (`TRITON_UNREACHABLE`, incl. 7 s retry backoff) | 35.89 s → 11.25 s (3.2× faster) | same |
| 5,000-message burst — estimated end-to-end with Triton up (~10 ms inference) | ~28.3 s → ~4.3 s (~6.6× faster) | same (estimate, not a timed full run) |
| Stored window span (`window_end - window_start`) | 00:00:20 before and after — identical | same |
| Short path p50 / p99 | 113.8 ms / 131.2 ms (42 sensors × 8,400 readings) | saved `metrics.json` |
| Long path p50 | 815.9 ms (153 sensors, 295,497 readings; 5.33 ms per sensor-day) | same |
| Pre-#13 at 1,000 sensors | 699 ms p50 / 849 ms p99, model 4 ms, preprocessing 99% | [`research/evaluation/results.md`](../../research/evaluation/results.md) |
| Post spatial fix | 2,000 sensors 0.40 s p50; 5,000 sensors 1.29 s p50 | same, §7 |
| Target | sub-second per consumer across 6 Kafka partitions | same |

Legacy orchestrator benchmarks from root README §6 — **keep but label as legacy**, since the
runtime is now Flink (see [Benchmarks](../testing/benchmarks.md)):

- ingestion 40,941 readings/s (24.43 µs per reading), ring flush 15.55 µs;
- 100-reading batch mean 52.87 ms ± 4.12, p50 51.20 ms, p95 64.50 ms, p99 68.99 ms;
- pipeline ~1,891 readings/s with live Postgres persistence;
- >54% CPU headroom against a 150 ms real-time budget.

## 3. Functional / integration

Six scenarios are currently defined — see [Integration scenarios](../testing/integration-scenarios.md):

| # | Fault | Expected |
|---|---|---|
| S1 | nominal | `TRUSTED`, normal optimisation |
| S2 | out of range (15.5 m > 12.0 m) | quarantine, flood-valve relief |
| S3 | silence > 60 s | quarantine, maintenance dispatch |
| S4 | spatial cluster spoof | isolate, containment confirmed |
| S5 | jitter burst | `sensor_malfunction` (0.991) → technician |
| S6 | synthetic bitstream inversion | `not_sensor_data` (1.000) → isolate |

The older README/testbook claim eight scenarios (adding 24 h lookback and an ACL gate); those are
not in the current scenario file.

## 4. MLOps acceptance gates

| Check | Pass condition |
|---|---|
| Gate F1 drop | ≤ 0.01 vs production |
| Gate FPR rise | ≤ 0.01 vs production |
| Size ratio | ≤ 1.2× production |
| First model | F1 ≥ 0.5, FPR ≤ 0.1, size ≤ 50 MB |
| Candidate age | ≤ 48 h |
| Triton export parity | `atol = 1e-5`, `max_batch_size = 1024` |
| Deploy | health check passes, aliases updated, rollback on any failure |
| Reconcile | exactly one Triton READY version matching MLflow `production` |

Detail: [Comparison gate](../mlops/comparison-gate.md), [Triton export](../triton-export.md),
[Triton deploy](../triton-deploy.md), [Reconciliation](../mlops/reconcile.md).

## 5. Research topics index

Kept results pages, in pipeline order (from [`research/README.md`](../../research/README.md)):

| # | Topic | Question |
|---|---|---|
| 1 | datasets | loaders and Parquet copies |
| 2 | [cleaning](../../research/cleaning/results.md) | which Kalman setup to use |
| 3 | [decoupling](../../research/decoupling/results.md) | which method generalizes across sensor types |
| 4 | [general_model](../../research/general_model/results.md) | can one model serve all sensor types |
| 5 | [short_window](../../research/short_window/results.md) | anomalies inside one 20 s window |
| 6 | [long_window](../../research/long_window/results.md) | anomalies over 24 h |
| 7 | [optimization](../../research/optimization/results.md) | thresholds and feature choices |
| 8 | [evaluation](../../research/evaluation/results.md) | end-to-end evaluation and spatial fix |

## 6. Caveats

- Most numbers are `mean ± sample sd` over seeds on one machine, with faults injected into real
  data; injected faults are only as realistic as the fault functions.
- The generator-based tests are fixtures for unseen data, not a production workload.
- Recall figures are lower bounds: ~21% of 1 s stuck faults freeze for ≤5 readings and become
  indistinguishable from clean data.
- Some sources exceed the false-alarm budget individually (`array_of_things` 0.099,
  `uk_flood` 0.048 per sensor-day) even though the pooled figure meets it.
- The README benchmark figures predate the Flink-based runtime and should not be compared
  directly with the research latency numbers.
