# Guardian Layer

## 1. Prerequisites

This project uses Docker Compose to run PostgreSQL and a three-broker Apache Kafka cluster.

Requirements:
- Docker Engine or Docker Desktop running.
- Docker Compose.
- Python and `uv` to run the project tests.

## 2. Environment Configuration

Create your local environment file:

```bash
cp .env.example .env
```

Edit `.env` and set all required passwords. Generate strong random passwords with:

```bash
openssl rand -hex 32
```

Use a different password for each variable. Never commit the real `.env` file to Git.

| Variable | Required | Default | Description |
|---|---|---|---|
| `POSTGRES_PASSWORD` | Yes | None | Password for the PostgreSQL user |
| `POSTGRES_USER` | No | `guardian` | PostgreSQL username |
| `POSTGRES_DB` | No | `guardian` | PostgreSQL database name |
| `KAFKA_BROKER_PASSWORD` | Yes | None | Shared password used for broker-to-broker authentication |
| `KAFKA_ADMIN_PASSWORD` | Yes | None | Password used by the Kafka initialization service to create topics and ACLs |
| `KAFKA_CLIENT_PASSWORD` | Yes | None | Password for the Guardian application producer (`guardian`) |

All four password variables must be set to non-empty values before running Docker Compose. Compose validates the full configuration even when only one service is requested.

## 3. PostgreSQL

The database uses the `postgres:16-alpine` image.

Start PostgreSQL:

```bash
docker compose up -d postgres
```

PostgreSQL listens on `127.0.0.1:5432` on the host and stores its data in the persistent `postgres_data` volume.

The application reads the `GUARDIAN_DATABASE_URL` variable:

- From the host:

  `postgresql+psycopg://guardian:<POSTGRES_PASSWORD>@127.0.0.1:5432/guardian`

- From another Compose service:

  `postgresql+psycopg://guardian:<POSTGRES_PASSWORD>@postgres:5432/guardian`

Replace `<POSTGRES_PASSWORD>` with the configured password. If the password contains special URL characters, percent-encode them.

PostgreSQL initializes its user and database when the data volume is empty. Changing the environment variables later does not automatically update an existing database.

**Warning:** `docker compose down -v` deletes persistent volumes and can permanently remove database data. Use it only when you intentionally want to delete that data.

## 4. Kafka Cluster

The Kafka infrastructure uses `apache/kafka:3.8.0` in KRaft mode. KRaft allows Kafka to manage cluster metadata without a separate ZooKeeper service.

### Cluster topology

The cluster contains three Kafka brokers:

| Service | Node ID | Host port |
|---|---:|---:|
| `kafka-1` | 1 | `29094` |
| `kafka-2` | 2 | `29095` |
| `kafka-3` | 3 | `29096` |

The host ports are bound to localhost. Within the Docker Compose network, brokers communicate using their service names and port `19094`.

Each broker has its own persistent volume:

- `kafka1_data`
- `kafka2_data`
- `kafka3_data`

### Start the cluster

After configuring `.env`, start the services:

```bash
docker compose up -d
```

Check the service status:

```bash
docker compose ps
```

Inspect the initialization logs:

```bash
docker compose logs kafka-init
```

The initialization service waits for Kafka to become available, creates the topics if they do not exist, and configures producer permissions. It exits after successful initialization.

### Topics

The initialization service creates the following topics:

| Topic | Partitions | Replication factor |
|---|---:|---:|
| `telemetry-ingest` | 6 | 3 |
| `video-frames-ingest` | 4 | 3 |
| `spatial-anomalies` | 3 | 3 |

A replication factor of 3 means each partition has replicas distributed across the three brokers.

The configuration sets `min.insync.replicas` to 2. For writes using `acks=all`, Kafka requires at least two in-sync replicas to acknowledge the write.

This configuration is designed to tolerate one broker failure when the remaining replicas are healthy and in sync. Actual failover behavior must be verified in a running Docker environment.

### Authentication and authorization

Kafka clients use SASL/PLAIN authentication.

- `broker` is used for broker-to-broker authentication.
- `admin` is used by the initialization service.
- `guardian` is the application producer account.

The initialization script grants `guardian` the `Write` and `Describe` permissions on the three application topics. The `broker` and `admin` accounts are configured as Kafka superusers.

For applications running on the host, use these bootstrap servers:

```text
localhost:29094,localhost:29095,localhost:29096
```

A producer client configuration should include:

```properties
bootstrap.servers=localhost:29094,localhost:29095,localhost:29096
security.protocol=SASL_PLAINTEXT
sasl.mechanism=PLAIN
sasl.jaas.config=org.apache.kafka.common.security.plain.PlainLoginModule required username="guardian" password="<KAFKA_CLIENT_PASSWORD>";
```

Replace `<KAFKA_CLIENT_PASSWORD>` with the value configured in `.env`. Do not commit real passwords or credentials to Git.

**Security note:** `SASL_PLAINTEXT` provides authentication but does not encrypt network traffic. For production or untrusted networks, configure TLS and use `SASL_SSL`.

## 5. Tests and Validation

Run the infrastructure configuration tests:

```bash
uv run pytest tests/infra/test_compose.py -q
```

Run the complete test suite:

```bash
uv run pytest tests -v
```

Validate the Docker Compose configuration:

```bash
docker compose config
```

Python tests validate the configuration structure and expected settings. They do not prove that Kafka starts successfully, that authentication works at runtime, or that broker failover succeeds. These checks require a working Docker environment.

## 6. Waiting for PostgreSQL

PostgreSQL has a healthcheck based on `pg_isready`.

A Compose service that depends on PostgreSQL can wait for the database to become healthy:

```yaml
services:
  my-service:
    depends_on:
      postgres:
        condition: service_healthy
```

If a service also depends on Kafka, configure its Kafka dependencies separately. The `depends_on` directive alone does not guarantee that Kafka is ready to accept authenticated requests. A Kafka readiness check is still required.
