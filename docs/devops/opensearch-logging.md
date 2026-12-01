# Service logs to OpenSearch (Fluent Bit)

Every Docker Compose container in the `root` project writes its stdout and
stderr to Docker's `json-file` log files. The `fluent-bit` service tails those
files from the host, adds metadata, masks credentials and sends each line to
OpenSearch (Aiven in the target setup). Applications never talk to OpenSearch
themselves. The local Elasticsearch output (`guardian-logs`) is still fed for
dual-ship/debug. Grafana log panels read **OpenSearch** (`logs-*`) via the
`grafana-opensearch-datasource` plugin (#159).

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

## Until Aiven is live

Compose now **refuses to start** (any `docker compose up`, even of one
service) without `OPENSEARCH_HOST`, `OPENSEARCH_PORT`, `OPENSEARCH_USER` and
the two secret files `secrets/opensearch_fluentbit.conf` and
`secrets/opensearch_ca.pem`. Until the Aiven service is connected, keep
`docker compose up` working by running the local OpenSearch stack:

1. Create the local secrets and certificates once, as in
   [Local OpenSearch stack](#local-opensearch-stack-dev-only) below (never
   overwrite files that already exist in `secrets/`).
2. Start it and create the `fluentbit` user, role, ISM policy and template
   (the `up -d`, `local_init` and `main` commands below).
3. Export `OPENSEARCH_HOST=opensearch-local OPENSEARCH_PORT=9200
   OPENSEARCH_USER=fluentbit` (in your shell or your untracked `.env`), then
   `docker compose up` as usual.

Without the local stack running, the rest of compose still starts once the
variables and files exist; Fluent Bit then keeps the logs in its buffer and
retries until an OpenSearch answers (see Known limits).

## Aiven setup

The service is a single node. Fluent Bit uses the service's admin account
(`avnadmin`), as agreed with the lead: on Aiven, `avnadmin` cannot create
users (the security REST API returns 403; users are managed from the Aiven
console), and no separate account is made for now.

1. Ask the lead for the OpenSearch API host, port, user and password, and put
   them in your untracked `.env` as `OPENSEARCH_HOST`, `OPENSEARCH_PORT`,
   `OPENSEARCH_USER` and `OPENSEARCH_PASSWORD`. Never commit them.
2. The service certificate is issued by Let's Encrypt, so the public CA bundle
   is enough; no download from the console is needed:

   ```bash
   cp "$(uv run python -c 'import certifi; print(certifi.where())')" secrets/opensearch_ca.pem
   ```

3. Write the password files without printing them (PowerShell, from the repo
   root):

   ```powershell
   $m=@{}; Get-Content .env | Where-Object { $_ -match '^\s*([A-Za-z_]+)\s*=(.*)$' } | ForEach-Object { $m[$Matches[1]]=$Matches[2].Trim().Trim('"') }; [IO.File]::WriteAllText("$PWD\secrets\aiven_admin_password.txt", $m['OPENSEARCH_PASSWORD']); [IO.File]::WriteAllText("$PWD\secrets\opensearch_fluentbit.conf", "@SET OPENSEARCH_PASSWORD=$($m['OPENSEARCH_PASSWORD'])`n")
   ```

4. Write `secrets/opensearch.aiven.yaml` with the same keys as
   `config/opensearch.yaml` (`host`, `port`, `user`,
   `password_file: secrets/aiven_admin_password.txt`,
   `ca_file: secrets/opensearch_ca.pem`, and the rest unchanged). It stays in
   `secrets/` so the Aiven host is not committed. Set `retention_days` once
   the lead has chosen it (14 is a placeholder).
5. Run the setup once:

   ```bash
   GUARDIAN_LAYER_LOG=INFO GUARDIAN_OPENSEARCH_CONFIG=secrets/opensearch.aiven.yaml uv run python -m guardian_layer.opensearch.main
   ```

   It creates or updates the ISM policy `logs-retention` (deletes indices
   older than `retention_days`, attached to new `logs-*` indices) and the index
   template `logs` (one shard, no replica, keyword mappings for the metadata
   fields). Running it again is safe. On 2026-11-26 it printed
   `opensearch logs-retention created` and `opensearch logs created`.
6. Start the stack. A probe line then arrived in `logs-guardian-2026.11.26`
   (health green, 1 shard, 0 replicas, policy `logs-retention`) with
   `service`, `container_name`, `environment`, `level` and `@timestamp` set,
   and a planted `password=...` line was stored as `password=[REDACTED]`.

If a write-only user is added later (Aiven console: a service user with an ACL
`logs-*` = `write`), only `secrets/opensearch_fluentbit.conf` and
`OPENSEARCH_USER` change; no code change is needed.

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
`secrets/postgres_grafana_password.txt` (Supabase reader password for Grafana),
`secrets/elastic_grafana_password.txt` (local ES dual-ship only), and
`secrets/opensearch_grafana_password.txt`. For a local run, random values work:

```bash
for f in postgres_password.txt postgres_grafana_password.txt elastic_grafana_password.txt opensearch_grafana_password.txt; do
  [ -e secrets/$f ] || openssl rand -hex 24 | tr -d '\n' > secrets/$f
done
```

Start OpenSearch, then create the least-privilege `fluentbit` ingest user,
`grafana_reader` read user, and apply the ISM policy and template:

```bash
docker compose -f docker-compose.opensearch-local.yml up -d
GUARDIAN_LAYER_LOG=INFO GUARDIAN_OPENSEARCH_CONFIG=config/opensearch.local.yaml \
  uv run python -m guardian_layer.opensearch.local_init
GUARDIAN_LAYER_LOG=INFO GUARDIAN_OPENSEARCH_CONFIG=config/opensearch.local.yaml \
  uv run python -m guardian_layer.opensearch.main
```

Expected output ends with lines like
`opensearch fluentbit_ingest updated`, `opensearch grafana_reader updated`,
`opensearch logs-retention updated` and `opensearch logs updated`
(`created` on the first run).

The local OpenSearch publishes `127.0.0.1:9201` on the host (the main
stack's `elasticsearch` already has 9200). Inside the `shared-backend` network
it is still `opensearch-local:9200`, which is what Fluent Bit uses.

Start the monitoring services and Fluent Bit against the local OpenSearch (put
the three passwords in your shell first, for example with
`export ELASTIC_PASSWORD=$(openssl rand -hex 24)`; do not commit them):

```bash
export ELASTICSEARCH_PASSWORD=$ELASTIC_PASSWORD
export OPENSEARCH_HOST=opensearch-local OPENSEARCH_PORT=9200 OPENSEARCH_USER=fluentbit
export OPENSEARCH_GRAFANA_USER=grafana_reader
# Supabase session pooler for Grafana Postgres panels (or local values for smoke tests)
export POSTGRES_GRAFANA_HOST=... POSTGRES_GRAFANA_USER=reader.<project-ref>
docker compose up -d grafana fluent-bit
```

To query the local OpenSearch from the host (Windows curl needs
`--ssl-no-revoke` because the local CA has no revocation endpoint):

```bash
os() { curl -s --ssl-no-revoke --cacert secrets/opensearch_ca.pem \
  -u "admin:$(cat secrets/opensearch_admin_password.txt)" "https://localhost:9201/$1"; }
os "_cat/indices/logs-*?v&h=index,docs.count"
```

Stop it all (volumes are kept):

```bash
docker compose down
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
   docker compose restart fluent-bit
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

   Both inputs scan for new files every 5 s, so a new task-log file shows up
   within seconds (6 s in the last run).

8. **Grafana.** OpenSearch `logs-*` (Grafana uid `guardian-opensearch`) holds
   the lines with `@timestamp`, `level`, `container_name`, and `message`.
   Query through Grafana itself:

   ```bash
   curl -s -u "admin:$GF_SECURITY_ADMIN_PASSWORD" -H 'Content-Type: application/json' \
     http://localhost:3000/api/ds/query -d '{"from":"now-1h","to":"now","queries":[{"refId":"A",
     "datasource":{"uid":"guardian-opensearch"},"query":"message:acceptance-139",
     "metrics":[{"type":"logs","id":"1"}],"bucketAggs":[],"timeField":"@timestamp"}]}'
   ```

Against Aiven (2026-11-26), checks 1, 2, 5 and 6 were run with one labelled
probe container and Fluent Bit only (see [Aiven setup](#aiven-setup), step 6).
The outage and restart checks (3 and 4) and a full-stack run against Aiven
remain to do.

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

- On its first start (or after the `fluent_bit_state` volume is removed),
  Fluent Bit reads every container's current log file from the start
  (`Read_from_Head On`), so up to 10 MB of history per container is shipped
  with its original timestamps. Losing the volume ships those lines again
  (duplicates). Files already in the offset DB resume where they stopped.
- `Retry_Limit no_limits`: chunks are retried until OpenSearch takes them,
  bounded only by `storage.total_limit_size 1G`; once that is full, Fluent
  Bit drops the oldest chunks. A chunk OpenSearch rejects every time (a
  "poison" chunk, for example a mapping conflict) is retried forever and
  holds its share of the buffer; look for repeated `failed to flush chunk`
  lines in `docker logs fluent-bit` (not tested).
- The `context` field of the JSON console lines (extra logging fields) stays
  one JSON string in OpenSearch, not an object, as in `guardian-logs`.
- `GUARDIAN_LAYER_LOG_FORMAT=json` is also set on the Flink services
  (`jobmanager`, `taskmanager`, `job-submitter`, through the shared Flink
  environment), so their Python logs are JSON too.
- Host-side buffering is bounded by Docker's log rotation (`10m` x 5 files per
  container) and Fluent Bit's `storage.total_limit_size 1G`.
