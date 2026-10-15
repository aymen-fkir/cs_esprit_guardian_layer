# cs_esprit_guardian_layer

## Database (Postgres)

`docker-compose.yml` runs Postgres 16. Set it up once:

```bash
cp .env.example .env
# edit .env and set POSTGRES_PASSWORD and ELASTIC_PASSWORD to strong values
docker compose up -d postgres
```

Until `.env` has `POSTGRES_PASSWORD` and `ELASTIC_PASSWORD`, **every** `docker compose` command fails (also kafka-only ones such as `docker compose up kafka`), because Compose reads the whole file first.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `POSTGRES_PASSWORD` | yes | none | password of the database user; an unset or empty value stops Compose with an error |
| `POSTGRES_USER` | no | `guardian` | database user |
| `POSTGRES_DB` | no | `guardian` | database name |

Postgres reads these only when the `postgres_data` volume is empty (first start). Changing them in `.env` later does not change an existing database; run `docker compose down -v` (this deletes the data) or change the user in `psql` with `ALTER USER`.

Data lives in the `postgres_data` volume, so it survives `docker compose down`; `docker compose down -v` deletes it. Postgres listens on `127.0.0.1:5432` only.

The app reads `GUARDIAN_DATABASE_URL`:

- from the host: `postgresql+psycopg://guardian:<POSTGRES_PASSWORD>@127.0.0.1:5432/guardian`
- from another Compose service: `postgresql+psycopg://guardian:<POSTGRES_PASSWORD>@postgres:5432/guardian`

Use a password of letters and digits (as `openssl rand -hex 16` gives), or percent-encode it in the URL: characters such as `@ / : # ? %` break it.

## Log storage (Elasticsearch)

The stack also includes a non-blocking Elasticsearch service for application logs. Start it with:

```bash
docker compose up -d elasticsearch
```

Set `ELASTIC_PASSWORD` in `.env` to a strong password. Pass the same value to the Python process as `ELASTICSEARCH_PASSWORD`; the logger authenticates as the `elastic` user by default. Elasticsearch security is enabled, and its HTTP port is published on localhost only. HTTP TLS is disabled for this local Compose setup, so do not expose the service beyond a trusted development machine.

The logger sends records only when `GUARDIAN_ELASTICSEARCH_URL` is set to a non-empty endpoint. Use `http://localhost:9200` when Python runs on the host, or `http://elasticsearch:9200` from a container on the Compose network. Endpoint, batching, retry, and shutdown settings live in the `elasticsearch` section of `config/settings.yaml`; the endpoint can be overridden by environment, while credentials remain in environment variables. Python does not load `.env` files automatically, so export them when running the app directly. Set `GUARDIAN_LAYER_LOG=INFO` to include informational events; warnings and errors are logged by default.

Records are serialized before entering a bounded in-memory queue and sent by a lazily started background worker in short batches. Transient connection errors, HTTP 429, and HTTP 5xx responses are retried using exponential backoff. During an outage, errors written to stderr are rate-limited, and dropped records are counted on the handler. `flush()` and `logging.shutdown()` wait for queued events up to the configured shutdown timeout. Each event gets a stable ID so a retried batch does not create duplicate documents. Context is stored as JSON text to avoid Elasticsearch mapping conflicts when callers use the same context key with different value types.

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `ELASTIC_PASSWORD` | yes | none | Password for Elasticsearch's built-in `elastic` user in Compose |
| `ELASTICSEARCH_PASSWORD` | yes for the Python logger | none | Password for the Python client; set it to the same value as `ELASTIC_PASSWORD` |
| `GUARDIAN_ELASTICSEARCH_URL` | no | empty (disabled) | Authenticated Elasticsearch endpoint for application logs |

Use the Elasticsearch endpoint in your service configuration:

```python
from guardian_layer.logger import get_logger

logger = get_logger(__name__)
logger.info("service started", component="guardian")
```

The documents are indexed in the `guardian-logs` index.

### Making a service wait for Postgres

Postgres has a healthcheck (`pg_isready`). A service that needs the database adds one line, and Compose then starts it only once Postgres is healthy:

```yaml
services:
  my-service:
    <<: *wait-for-postgres
```

A service that already has its own `depends_on` must list postgres there itself, because the merge key does not combine the two. Use the mapping form, since the list form (`- kafka`) cannot carry a condition:

```yaml
    depends_on:
      kafka:
        condition: service_started
      postgres:
        condition: service_healthy
```
