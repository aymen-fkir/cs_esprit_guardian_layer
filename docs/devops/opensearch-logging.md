# Service logs to OpenSearch (Fluent Bit)

Every Docker Compose container in the `root` project writes its stdout and
stderr to Docker's `json-file` log files. The `fluent-bit` service tails those
files from the host, adds metadata, masks credentials and sends each line to
OpenSearch (Aiven in the target setup). Applications never talk to OpenSearch
themselves. The local Elasticsearch output (`guardian-logs`) is still fed, so
the Grafana log panels keep working.

## What goes where

| Index | Services |
|---|---|
| `logs-guardian-YYYY.MM.DD` | `action-taker`, `device-metadata-producer`, other Guardian app services |
| `logs-flink-YYYY.MM.DD` | `jobmanager`, `taskmanager`, `job-submitter` |
| `logs-kafka-YYYY.MM.DD` | `kafka-*` (brokers, `kafka-init`, `kafka-ui`) |
| `logs-airflow-YYYY.MM.DD` | `airflow*` services and Airflow task-log files |
| `logs-mlflow-YYYY.MM.DD` | `mlflow*` |
| `logs-triton-YYYY.MM.DD` | `triton*` |
| `logs-other-YYYY.MM.DD` | everything else (postgres, elasticsearch, grafana, vault-agent, ...) |

Each record has `@timestamp` (the Docker time of the line, the only time
field), `service`, `container_name`, `environment`, `level`, `index_group` and
`message`. A line that is a JSON object (the Guardian services log JSON when
`GUARDIAN_LAYER_LOG_FORMAT=json`) keeps its other fields too. Airflow task logs
also get `dag_id`, `task_id`, `run_id` and `try_number`.

Not shipped: Fluent Bit's own logs, containers from any other compose project
(including the local OpenSearch stack below), and containers without the
`json-file` tag/labels options.

Credentials are masked before indexing (`password=...`, `Bearer ...`,
`Basic ...`, `user:pass@` in URLs, JWT/JWE-shaped tokens, and values of keys
such as `password`, `secret`, `token`, `authorization`, `api_key`).

## Before any `docker compose up`

The compose files now need these before **any** `up`, even of one service,
because compose checks the whole file:

- env vars `OPENSEARCH_HOST`, `OPENSEARCH_PORT`, `OPENSEARCH_USER` (with the
  existing `ELASTIC_PASSWORD`, `ELASTICSEARCH_PASSWORD`,
  `GF_SECURITY_ADMIN_PASSWORD`);
- `secrets/opensearch_fluentbit.conf`: one line,
  `@SET OPENSEARCH_PASSWORD=<the Fluent Bit user's password>`;
- `secrets/opensearch_ca.pem`: the CA that signed the OpenSearch certificate.

The password is read by Fluent Bit from the secret file, so it is not in
`docker inspect` output.

## Aiven setup (not yet run — needs Aiven access)

These steps are written from the design; nobody has run them against Aiven yet.

1. In the Aiven console, create a service user for Fluent Bit (for example
   `fluentbit`) with write and create-index rights on `logs-*` only: either an
   Aiven ACL rule `logs-*` = `write` (plus create-index), or, if the security
   plugin is enabled on the service, a role with `indices:data/write/*`,
   `indices:admin/create` and `indices:admin/mapping/put` on `logs-*`, mapped to
   that user.
2. Download the project CA certificate to `secrets/opensearch_ca.pem`.
3. Write `secrets/opensearch_fluentbit.conf` with
   `@SET OPENSEARCH_PASSWORD=<fluentbit user's password>`.
4. Fill `config/opensearch.yaml` (`host`, `port`, `user` of an account that can
   manage ISM policies and index templates, and `password_file` pointing at
   that account's password file) and set `retention_days` once the lead has
   chosen it (14 is a placeholder).
5. Run the setup once:

   ```bash
   GUARDIAN_LAYER_LOG=INFO uv run python -m guardian_layer.opensearch.main
   ```

   It creates or updates the ISM policy `logs-retention` (deletes indices
   older than `retention_days`, attached to new `logs-*` indices) and the index
   template `logs` (keyword mappings for the metadata fields). Running it again
   is safe.
6. Set `OPENSEARCH_HOST`, `OPENSEARCH_PORT` and `OPENSEARCH_USER=fluentbit`
   and start the stack.

### Changing the retention later

Edit `retention_days` and run step 5 again. This updates the policy, but
indices already managed by the old policy version keep it. To move them, call
`POST _plugins/_ism/change_policy/logs-*` with `{"policy_id": "logs-retention"}`
(also not yet run).

## Local OpenSearch stack (dev only)

`docker-compose.opensearch-local.yml` runs a single-node OpenSearch 3.10.0 with
TLS and the security plugin, as a stand-in for Aiven. It is its own compose
project, so Fluent Bit drops its logs. Run from the repo root in Git Bash.

One-time files (all under the gitignored `secrets/`):

```bash
bash scripts/opensearch-local-certs.sh
# then write by hand, never commit:
#   secrets/opensearch_admin_password.txt     strong password (upper, lower, digit, special)
#   secrets/opensearch_fluentbit_password.txt the fluentbit user's password
#   secrets/opensearch_fluentbit.conf         @SET OPENSEARCH_PASSWORD=<same value>
docker network create shared-backend   # once, if missing
```

The monitoring services also need `secrets/postgres_password.txt`,
`secrets/postgres_grafana_password.txt` and
`secrets/elastic_grafana_password.txt`. For a local run, random values work:

```bash
for f in postgres_password.txt postgres_grafana_password.txt elastic_grafana_password.txt; do
  [ -e secrets/$f ] || openssl rand -hex 24 | tr -d '\n' > secrets/$f
done
```

Start OpenSearch, then create the least-privilege `fluentbit` user and role, and
apply the ISM policy and template:

```bash
docker compose -f docker-compose.opensearch-local.yml up -d
GUARDIAN_LAYER_LOG=INFO GUARDIAN_OPENSEARCH_CONFIG=config/opensearch.local.yaml \
  uv run python -m guardian_layer.opensearch.local_init
GUARDIAN_LAYER_LOG=INFO GUARDIAN_OPENSEARCH_CONFIG=config/opensearch.local.yaml \
  uv run python -m guardian_layer.opensearch.main
```

Expected output ends with lines like
`opensearch fluentbit_ingest updated`, `opensearch logs-retention updated` and
`opensearch logs updated` (`created` on the first run).

**Port clash.** Both the local OpenSearch and the main compose's
`elasticsearch` publish `127.0.0.1:9200`. To run both, drop Elasticsearch's
host port with an override file kept outside the repo, and reach
Elasticsearch with `docker exec` instead:

```bash
cat > /tmp/no-es-port.yml <<'EOF'
services:
  elasticsearch:
    ports: !reset []
EOF
```

Start the monitoring services and Fluent Bit against the local OpenSearch (put
the three passwords in your shell first, for example with
`export ELASTIC_PASSWORD=$(openssl rand -hex 24)`; do not commit them):

```bash
export ELASTICSEARCH_PASSWORD=$ELASTIC_PASSWORD
export OPENSEARCH_HOST=opensearch-local OPENSEARCH_PORT=9200 OPENSEARCH_USER=fluentbit
docker compose -f docker-compose.yml -f /tmp/no-es-port.yml up -d \
  postgres elasticsearch grafana-postgres-init grafana-elasticsearch-init grafana fluent-bit
```

To query the local OpenSearch from the host (Windows curl needs
`--ssl-no-revoke` because the local CA has no revocation endpoint):

```bash
os() { curl -s --ssl-no-revoke --cacert secrets/opensearch_ca.pem \
  -u "admin:$(cat secrets/opensearch_admin_password.txt)" "https://localhost:9200/$1"; }
os "_cat/indices/logs-*?v&h=index,docs.count"
```

Stop it all (volumes are kept):

```bash
docker compose -f docker-compose.yml -f /tmp/no-es-port.yml down
docker compose -f docker-compose.opensearch-local.yml down
```

## Acceptance checks

These use the `os` helper above. Services that can't run on a machine
without Kafka secrets or a Vault AppRole can be stood in for by a probe
container that carries the same labels compose would set:

```bash
probe() { svc=$1; shift; MSYS_NO_PATHCONV=1 docker run --name "probe-$svc-$(date +%s)" \
  --label acceptance-139=probe --log-driver json-file --log-opt max-size=10m \
  --log-opt tag="probe-$svc" --log-opt labels=com.docker.compose.service,com.docker.compose.project \
  --label com.docker.compose.project=root --label com.docker.compose.service="$svc" \
  alpine:3.20.3 sh -c "$*"; }
probe kafka-1 "echo 'ERROR acceptance-139 kafka-1'"
# clean up afterwards
docker rm -f $(docker ps -aq --filter label=acceptance-139=probe)
```

1. **A forced error per service is searchable within 60 s.**

   ```bash
   docker exec postgres psql -U guardian -d guardian -c "SELECT 'acceptance-139 postgres'::int"
   docker exec elasticsearch sh -c 'echo "ERROR acceptance-139 elasticsearch" > /proc/1/fd/1'
   docker exec grafana sh -c 'echo "level=error msg=\"acceptance-139 grafana\"" > /proc/1/fd/1'
   os "logs-*/_search?q=message:acceptance-139&size=100"
   ```

   A Guardian service in JSON mode writes lines like this one, produced on the
   host by the real formatter:

   ```bash
   GUARDIAN_LAYER_LOG_FORMAT=json GUARDIAN_LAYER_LOG=INFO ELASTICSEARCH_PASSWORD= uv run python -c \
     "from guardian_layer.utils.logger import get_logger; get_logger('guardian_layer.acceptance').error('acceptance-139 action-taker json')"
   ```

   ```json
   {"@timestamp":"2026-11-23T01:13:21.344095+00:00","level":"ERROR","logger":"guardian_layer.acceptance","message":"acceptance-139 action-taker json"}
   ```

   With the full stack running, the same check is
   `docker compose exec action-taker python -c "from guardian_layer.utils.logger import get_logger; get_logger('guardian_layer.acceptance').error('acceptance-139 action-taker')"`
   (not yet run — needs the Kafka and Vault setup).

2. **Metadata.** Every hit from check 1 has `service`, `container_name`,
   `environment`, `level` and `@timestamp`.

3. **OpenSearch outage.** Stop OpenSearch, write 20 lines, wait 2 minutes,
   start it again; all 20 arrive (Fluent Bit logs `failed to flush chunk ...
   retry in N seconds` meanwhile).

   ```bash
   docker compose -f docker-compose.opensearch-local.yml stop
   docker exec elasticsearch sh -c 'for i in $(seq 1 20); do echo "acceptance-139 outage-$i" > /proc/1/fd/1; done'
   sleep 120
   docker compose -f docker-compose.opensearch-local.yml start
   os "logs-*/_count?q=service:elasticsearch%20AND%20message:outage*"
   ```

4. **Fluent Bit restart while lines are written.** No gaps; duplicates would be
   acceptable (at-least-once).

   ```bash
   docker exec elasticsearch sh -c 'for i in $(seq 1 60); do echo "acceptance-139 restart-$i" > /proc/1/fd/1; sleep 0.5; done' &
   sleep 8
   docker compose -f docker-compose.yml -f /tmp/no-es-port.yml restart fluent-bit
   os "logs-*/_search?q=service:elasticsearch%20AND%20message:restart*&size=500"
   ```

5. **ISM.** Every `logs-*` index shows policy `logs-retention`, enabled:

   ```bash
   os "_plugins/_ism/explain/logs-*"
   ```

6. **Redaction.** Log a fake password and search for it as a phrase (unquoted,
   `planted-139` is split into `planted` and `139` and matches other lines):

   ```bash
   docker exec postgres psql -U guardian -d guardian -c "SELECT 'acceptance-139 redact password=planted-139'::int"
   os "logs-*/_count?q=%22planted-139%22"        # count 0
   os "logs-*/_search?q=message:redact"          # shows password=[REDACTED]
   docker exec elasticsearch sh -c 'curl -s -u "elastic:$ELASTIC_PASSWORD" "localhost:9200/guardian-logs/_count?q=%22planted-139%22"'   # count 0
   ```

7. **Airflow task logs.** Copy a fixture task log into the `airflow_logs`
   volume in Airflow's default layout and search by `dag_id` and `run_id`:

   ```bash
   D='dag_id=train_short_models/run_id=manual__2026-11-23T01:00:00+00:00/task_id=train_model'
   printf 'acceptance-139 airflow task started\n{"level": "ERROR", "message": "acceptance-139 airflow task failed"}\n' |
     MSYS_NO_PATHCONV=1 docker run --rm -i -v root_airflow_logs:/logs alpine:3.20.3 \
       sh -c "mkdir -p '/logs/$D' && cat > '/logs/$D/attempt=1.log'"
   os "logs-airflow-*/_search?q=dag_id:train_short_models%20AND%20run_id:*"
   ```

   Both lines come back with `service: airflow-task`, `task_id: train_model`,
   `try_number: 1`, the second one with `level: ERROR`.

   A new task-log file can take up to a minute to show up: this input keeps
   Fluent Bit's default 60 s scan for new files (the Docker input scans every 5 s).

8. **Grafana.** The `guardian-logs` index (Grafana's Elasticsearch datasource)
   still gets the new lines with its four fields (`@timestamp`, `level`,
   `logger`, `message`). Query it through Grafana itself:

   ```bash
   curl -s -u "admin:$GF_SECURITY_ADMIN_PASSWORD" -H 'Content-Type: application/json' \
     http://localhost:3000/api/ds/query -d '{"from":"now-1h","to":"now","queries":[{"refId":"A",
     "datasource":{"uid":"guardian-elasticsearch"},"query":"message:acceptance-139",
     "metrics":[{"type":"logs","id":"1"}],"bucketAggs":[],"timeField":"@timestamp"}]}'
   ```

Against Aiven, checks 1–6 are repeated with `OPENSEARCH_*` pointing at Aiven
and queries sent with the Aiven CA and an account that can read `logs-*`
(not yet run — needs Aiven access).

## Airflow contract (#146)

Fluent Bit reads Airflow task logs from files, because container stdout only
has the scheduler/worker/webserver process logs. For `dag_id`/`run_id` search
to work, Airflow must:

- store task logs in the named volume `airflow_logs`, mounted at
  `$AIRFLOW_HOME/logs`;
- keep the default `log_filename_template`
  (`dag_id=<dag>/run_id=<run>/task_id=<task>/[map_index=<n>/]attempt=<n>.log`),
  or tell #139's owners if it changes;
- use the shared `x-logging` anchor on its services, like every other
  service, so their stdout goes to `logs-airflow-*` by the `airflow*` rule.

## Known limits

- Lines a container writes while Fluent Bit is not running are lost **if the
  container's log file is new to Fluent Bit** (created before Fluent Bit's
  first start, or while it was stopped): the tail input starts such files at
  the end. Files Fluent Bit already knows resume from their saved offset.
- An OpenSearch outage longer than the output's retry window
  (`Retry_Limit 10`) drops the chunks that run out of retries. The 2-minute
  outage above was fine.
- New Airflow task-log files are found by a 60 s scan (the tail default), so
  they can take close to the one-minute target to arrive.
- Host-side buffering is bounded by Docker's log rotation (`10m` x 5 files per
  container) and Fluent Bit's `storage.total_limit_size 1G`.
