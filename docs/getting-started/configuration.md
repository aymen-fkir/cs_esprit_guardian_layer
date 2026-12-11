# Configuration

There are three deliberately separate configuration mechanisms. Mixing them is the most common
source of "my change had no effect" problems.

## 1. Application settings — YAML only

`guardian_layer/utils/config.py::Settings` is a `pydantic-settings` `BaseSettings` with
`extra="forbid"`. Its `settings_customise_sources()` returns **only** a
`YamlConfigSettingsSource`: init arguments, environment variables and dotenv files are
intentionally excluded.

- Default file: `config/settings.yaml` (found via `find_project_root()`).
- Override: `GUARDIAN_CONFIG=/path/to/other.yaml`; a missing override raises `FileNotFoundError`.
- Access: `get_settings()` is cached with `lru_cache(maxsize=1)`.

Top-level blocks, all mirrored in `config/settings.yaml`:

| Block | Controls |
|---|---|
| `preprocess` | finite/dedup/normalise/resample steps, feature keys, `min_samples: 4`, `native_method: fft` |
| `static_check` | `down_after_seconds: 60.0`, `spoof_delta: 0.2`, `min_neighbors: 3`, `future_tolerance_seconds: 2.0` |
| `kalman` | cleaning `mode`, `noise`, `process_ratio`, `keep_repeats` |
| `inference` | `classes: [sensor_malfunction, not_sensor_data]`, `default_threshold: 0.5`, `short_window_min_rate: 0.5` |
| `long_window` | `grid_seconds: 300.0`, `window_seconds: [86400.0]`, `min_grid_points: 6` |
| `elasticsearch` | audit log index and endpoint |
| `kafka` / `mcp` | bootstrap and MCP URL |
| `mlflow`, `comparison_gate`, `triton_export`, `triton_deploy`, `mlflow_webhook` | MLOps lifecycle settings |
| `dataset_builder`, `training_orchestration` | dataset and Airflow settings |

Validators cross-check that the configured feature lists exactly match the keys `PreProcess`
writes (`EXPECTED_KEYS`) and that `long_window.min_grid_points >= preprocess.min_samples`.
A mismatch is a startup error, not a silent omission.

> [!WARNING]
> `docs/ai/pipelines.md` still lists the class default `down_after_seconds = 10.0`. The shipped
> `config/settings.yaml` value is `60.0`, which is what a configured run uses. The older page is
> kept unchanged; trust the YAML for behaviour.

## 2. Other YAML files

| File | Override variable | Consumer |
|---|---|---|
| `config/opensearch.yaml` | `GUARDIAN_OPENSEARCH_CONFIG` | `guardian_layer/opensearch/settings.py` |
| `config/opensearch.local.yaml` | — | local OpenSearch project |
| `config/datasets.yaml` | `GUARDIAN_DATASETS_CONFIG` | `guardian_layer/utils/dataset_config.py` |
| `config/research.yaml` | — | research notebooks (`research/shared/settings.py`); settings changed in a notebook do not reach workers |

## 3. Environment variables and overlays

Flink jobs and the Action Taker read environment variables at import / `open()` time. Values are
set in `compose/env/*.yml` overlays and the root Compose files:

- `compose/env/processing.dev.yml`, `processing.prod.yml`, `processing.prod-mock-twin.yml`
- `compose/env/monitoring.dev.yml`, `monitoring.prod.yml`
- `compose/env/triton.dev.yml`, `triton.prod.yml`
- `compose/env/mlops.prod.yml`, `airflow.prod.yml`

Important job variables include `ENVIRONMENT`, `PARALLELISM`, `KAFKA_BOOTSTRAP`,
`KAFKA_INPUT_TOPIC`, `KAFKA_VALIDATED_TOPIC`, `KAFKA_VERIFICATION_TOPIC`,
`KAFKA_ANOMALY_TOPIC`, `KAFKA_CONFIRMATION_TOPIC`, `KAFKA_DLQ_TOPIC`, the window/slide seconds,
`TRITON_GRPC_URL`, `TRITON_MODEL_NAME`, `*_DATABASE_URL`, `KEY_SOURCE`, `JWE_DECRYPT`,
`JWE_ENCRYPT_OUTPUT`, `JWE_ENCRYPT_CONFIRMATION`, `VAULT_SECRETS_DIR` and `MCP_URL`.

The Action Taker has its own two-source `Settings`: `ACTION_TAKER_` prefixed environment variables
first, then `action_taker/utils/settings.yaml` (override `ACTION_TAKER_CONFIG`). Its
`model_post_init()` applies environment overrides such as `KAFKA_BOOTSTRAP`, `MCP_URL`,
`JWE_DECRYPT` and prod secret paths. Dry-run is `ACTION_TAKER_DRY_RUN` (true in dev).

`SupabaseApiSettings` in `utils/config.py` is the one other `BaseSettings` class using an
`env_prefix` (`SUPABASE_`).

## Logging configuration

- `GUARDIAN_LAYER_LOG` — `ERROR`, `WARNING`, `INFO`, `DEBUG` or `off` (default `WARNING`).
- `GUARDIAN_LAYER_LOG_FORMAT=json` — one JSON object per line with `@timestamp`, `level`,
  `logger`, `message`, caller info, `context` and `exception`. Compose sets this for Guardian and
  Flink services; local runs stay plain text.
- Code always logs through `guardian_layer.utils.logger.get_logger(__name__)`, never `print`.

## How to decide where a setting belongs

| Kind of value | Put it in |
|---|---|
| Algorithm constants, feature lists, thresholds | `config/settings.yaml` |
| Deployment-specific endpoints, parallelism, feature flags | `compose/env/*.yml` or root Compose |
| Passwords, keys, tokens | `secrets/` files or Vault Agent templates |
| Research experiment parameters | `config/research.yaml` (not a notebook cell) |

## Related

[Configuration reference](../reference/configuration-reference.md) ·
[Secrets and Vault](secrets-and-vault.md) · [Run modes](run-modes.md)
