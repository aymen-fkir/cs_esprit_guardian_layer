# Test suite

## Running everything

```bash
uv run pytest                                   # -n auto --dist loadscope
uv run pytest tests/infra/test_compose.py -v    # Compose acceptance checks
uv run ruff check .
uv run ruff format .
uv run basedpyright                             # config in pyproject.toml
```

`pytest` is configured in `pyproject.toml` with `asyncio_default_fixture_loop_scope = function`
and `addopts = "-n auto --dist loadscope"`. Optional: `pytest-timeout`, `pytest-benchmark`,
`pytest-xdist`.

## Test groups

| Directory | Covers |
|---|---|
| `tests/infra/` | Compose structure and secrets, Triton compose, MLflow compose, Vault agent compose, Fluent Bit, InfluxDB dashboard |
| `tests/airflow/` | training orchestration, Triton export/deploy/reconcile/expiry DAGs, validation container, failure alerts, Airflow secrets |
| `tests/consumer_producer/` | static-check and model-inference operators, raw ingestor, Vault JWE/signature, processed sink and confirmations, enrichment |
| `tests/mlops/` | comparison gate, storage, pipeline, deploy (rollback/health/buckets/aliases), Triton, webhook, settings, live tests |
| `tests/supabase/` | bucket RLS denials and allowed access, dataset builder access |
| `tests/action_taker/`, `tests/opensearch/`, `tests/ai/`, `tests/pipelines/`, `tests/storage/`, `tests/research/`, `tests/utils/`, `tests/training/`, `tests/generator/` | subsystem unit tests |

## Compose acceptance checks

`tests/infra/test_compose.py` (with `conftest.py` merging the six service files) verifies:

- no literal passwords — `${...}` interpolation and `_FILE` secrets only;
- declared Docker secrets and `chmod`-style `.txt` names;
- PostgreSQL data on `postgres_data`, `pg_isready` healthcheck, loopback-only port;
- `.env` git-ignored and `.env.example` documenting all variables;
- three Kafka nodes sharing a `CLUSTER_ID`, node IDs 1–3, RF=3, min ISR=2, `StandardAuthorizer`,
  `KAFKA_ALLOW_EVERYONE_IF_NO_ACL_FOUND=false`, per-node volumes, `kafka-init` present;
- Grafana local-only port, OpenSearch plugin, correct secret references, Supabase datasource via
  `POSTGRES_GRAFANA_HOST` with `sslmode: require`, dashboard review fixes;
- all Dockerfiles under `container/`, correct dev/prod includes, prod requiring `KAFKA_BOOTSTRAP`,
  JWE enabled and dry-run disabled, decoupling of local Elasticsearch in prod.

Other infra tests assert pinned images, MLflow connection-pool math
(`workers*3*(pool+overflow)+2 ≤ 15`), Vault current/previous-version templates and RBAC
separation, log redaction and dashboard provisioning.

## Live / gated tests

| Test | Gate |
|---|---|
| `tests/mlops/triton/test_triton_export_live.py` | `TRITON_VALIDATE_URL` set |
| `tests/mlops/test_mlflow_live.py` | `MLFLOW_TRACKING_URI` set |
| `tests/mlops/smoke_test.py` (`mlops/smoke_test.py`) | MLflow stack running |

## Research reproducibility

Research results come from notebooks under `research/<topic>/` using helpers in
`research/shared/`. Each `results.md` states its reproduction line (notebook, shared function,
runtime and cache path). Do not edit notebook cells to change settings — edit
`config/research.yaml`.

## Documentation checks

After editing docs, verify relative links resolve (see the command in
[Code → docs map](../reference/code-to-docs.md)) and that every number still matches its source
in `research/`, `metrics.json`, `config/` or the Compose files.

## Related

[Integration scenarios](integration-scenarios.md) · [Benchmarks](benchmarks.md) ·
[Expected results](../research/expected-results.md)
