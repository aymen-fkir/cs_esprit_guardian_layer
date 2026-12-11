# Benchmarks

## Running the benchmark

```bash
uv run python scripts/benchmark_orchestrator.py
```

> [!NOTE]
> This script measures the **legacy single orchestrator** described in root README §6. The current
> runtime is four Flink jobs, so treat these figures as historical baselines. For current
> processing-path latency see the saved `metrics.json` and
> [Expected results](../research/expected-results.md).

## Legacy KPIs (README §6)

| KPI | Value |
|---|---|
| Ingestion throughput | 40,941 readings/s (24.43 µs per reading) |
| Sliding ring buffer flush | 15.55 µs |
| 100-reading batch mean | 52.87 ms ± 4.12 ms |
| p50 / p95 / p99 | 51.20 ms / 64.50 ms / 68.99 ms |
| Pipeline with live dual-table Postgres 16 | ~1,891 readings/s (528 µs effective per reading) |
| CPU headroom | >54% margin vs the 150 ms real-time budget |

## Current-path latency (from model metrics and research)

| Measurement | Value | Context |
|---|---|---|
| Short-window inference path | 113.8 ms p50, 131.2 ms p99 | 42 sensors × 8,400 readings |
| Long-window path | 815.9 ms p50 (5.33 ms per sensor-day) | 153 sensors, 295,497 readings |
| Kalman filter alone | 8.9 ms p50 | tuned smoother, 42 sensors × 200 readings (research/cleaning) |
| Evaluation at 1,000 sensors | 699 ms p50, 849 ms p99 | preprocessing dominates (99%) |
| Evaluation after spatial fix | 0.40 s p50 at 2,000; 1.29 s p50 at 5,000 sensors | target sub-second per consumer over 6 partitions |

## How to reproduce research latency

Each `research/<topic>/results.md` ends with a reproduction line naming the notebook, the
`research.shared.<module>` function, the number of seeds, the runtime and the cache directory
(typically `~/.cache/guardian_layer/`). Run the notebook with the `research` dependency group
installed. Settings that affect research come from `config/research.yaml`, not notebook cells.

## Caveats

- Benchmarks were run on one laptop; they are not a capacity guarantee.
- The legacy benchmark used a local Postgres and the old in-process orchestrator, not the Flink
  cluster with JWE, Vault and Triton.
- Research latency covers feature extraction + inference, not Kafka transport or database sink
  contention.

## Related

[Expected results](../research/expected-results.md) · [Test suite](test-suite.md) ·
[Flink jobs](../architecture/flink-jobs.md)
