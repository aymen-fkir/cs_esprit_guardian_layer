# Local setup

This is the shortest path to a working development stack. See
[Configuration](configuration.md) and [Secrets and Vault](secrets-and-vault.md) for details.

## 1. Clone and install

```bash
git clone https://github.com/your-org/<repo_name>.git
cd <repo_name>
uv sync
```

## 2. Create the environment file

```bash
cp .env.example .env
```

Key variables (defaults shown; full table in
[Configuration reference](../reference/configuration-reference.md)):

| Variable | Purpose | Default / example |
|---|---|---|
| `POSTGRES_USER` / `POSTGRES_DB` | Local PostgreSQL identity | `guardian` |
| `GUARDIAN_DATABASE_URL` | Application connection string | `postgresql://guardian:...@localhost:5432/guardian` |
| `ELASTIC_PASSWORD` / `ELASTICSEARCH_PASSWORD` | Elasticsearch admin and log client | generated hex secret |
| `GUARDIAN_ELASTICSEARCH_URL` | Audit log endpoint | `http://localhost:9200` |
| `KAFKA_BOOTSTRAP_SERVERS` | Broker addresses | `localhost:29094,localhost:29095,localhost:29096` |
| `GF_SECURITY_ADMIN_PASSWORD` | Grafana admin password | generated secret |
| `INFLUXDB_ORG` / `INFLUXDB_BUCKET` | Optional overrides | `guardian` / `telemetry` |

## 3. Generate secrets

```bash
mkdir -p secrets
for secret in \
  postgres_password.txt postgres_grafana_password.txt \
  elastic_grafana_password.txt opensearch_grafana_password.txt \
  kafka_broker_password.txt kafka_admin_password.txt kafka_client_password.txt \
  kafka_twin_password.txt kafka_brain_password.txt \
  kafka_broadcast_password.txt kafka_action_taker_password.txt; do
  if [ ! -f "secrets/$secret" ]; then
    openssl rand -hex 32 > "secrets/$secret"
    chmod 600 "secrets/$secret"
  fi
done
```

Then add the InfluxDB secrets used by monitoring and the Flink sink:

```bash
openssl rand -hex 32 > secrets/influxdb_token.txt
printf 'guardian' > secrets/influxdb_username.txt
openssl rand -hex 32 > secrets/influxdb_password.txt
```

Fluent Bit / Grafana additionally need `secrets/opensearch_fluentbit.conf` (one line,
`@SET OPENSEARCH_PASSWORD=<password>`) and `secrets/opensearch_ca.pem` (the Aiven project CA).
Put the Supabase reader password in `secrets/postgres_grafana_password.txt` and the OpenSearch
Grafana reader password in `secrets/opensearch_grafana_password.txt`.

## 4. Optional: Vault Agent credentials

Development runs with Vault inactive. To enable live key fetching, create
`vault/secrets/role_id` and `vault/secrets/secret_id` from your AppRole and set `VAULT_ADDR`
(and `VAULT_NAMESPACE=admin`, `ENVIRONMENT=prod` for HCP Vault). See
[Secrets and Vault](secrets-and-vault.md).

## 5. Start the development stack

```bash
docker network create shared-backend  # once
docker compose -f docker-compose.dev.yml up -d
docker compose ps
docker compose logs kafka-init        # topic provisioning and ACLs
```

The dev stack includes the local Kafka cluster, Flink with four submitted jobs, the Action Taker
in dry-run mode, Mock Twin, monitoring (Postgres, InfluxDB, Elasticsearch, Fluent Bit, Grafana)
and Triton. The MLOps/Airflow includes are deliberately commented out in
`docker-compose.dev.yml` — start them with the production file or their individual service files
when working on the training pipeline.

## 6. Verify

| Check | Command / URL |
|---|---|
| Services healthy | `docker compose ps` |
| Topics created | `docker compose logs kafka-init` |
| Flink jobs running | `http://localhost:8081` |
| Kafka UI | `http://localhost:8080` (user `admin`, password `secrets/kafka_admin_password.txt`) |
| Grafana | `http://localhost:3000` (user `admin`, password `GF_SECURITY_ADMIN_PASSWORD`) |
| InfluxDB | `http://localhost:8086` |
| Elasticsearch | `http://localhost:9200` |

## 7. Run the Python-side checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Containers cannot reach each other | Create the `shared-backend` network: `docker network create shared-backend`. |
| Kafka init fails with ACL errors | Check the six Kafka password files and that `KAFKA_ALLOW_EVERYONE_IF_NO_ACL_FOUND=false` is intentional. |
| Postgres auth fails after changing a password | Existing volume retains the old password; recreate the volume or alter the role. |
| Flink submitters fail to connect | Check `KAFKA_BOOTSTRAP_SERVERS` matches the exposed ports 29094–29096. |

## Where to go next

[Run modes](run-modes.md) · [Architecture](../overview/architecture.md) ·
[Integration scenarios](../testing/integration-scenarios.md)
