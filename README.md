# Guardian Layer

## 1. Prerequisites

Guardian Layer uses Docker Compose to run PostgreSQL, a three-broker Apache Kafka cluster, and Elasticsearch for application logs.

Requirements:

- Docker Engine or Docker Desktop running.
- Docker Compose.
- Python 3.12 or later and `uv` to run the project and its tests.
- OpenSSL to generate secure Kafka passwords.
- Sufficient host memory and disk space for the containers and persistent volumes.

### Elasticsearch host requirement

Elasticsearch requires the Linux kernel setting `vm.max_map_count` to be at least `262144`.

For Docker Desktop, verify the setting inside its Linux environment:

```bash
sysctl vm.max_map_count
```

Expected value:

```text
vm.max_map_count = 262144
```

If the value is lower, configure the Docker host or Linux environment before starting Elasticsearch.

## 2. Environment Configuration

### Create the environment file

Create a local `.env` file from the example:

```bash
cp .env.example .env
```

The `.env.example` file documents the environment variables used by the project.

The following variables are documented:

| Variable | Purpose |
|---|---|
| `POSTGRES_USER` | PostgreSQL username |
| `POSTGRES_DB` | PostgreSQL database name |
| `GUARDIAN_DATABASE_URL` | Database connection URL used by the application |
| `GUARDIAN_ELASTICSEARCH_URL` | Elasticsearch endpoint for application logs; an empty value disables Elasticsearch logging |

Elasticsearch credentials are not configured through `ELASTIC_PASSWORD` or `ELASTICSEARCH_PASSWORD` environment variables in the current setup. Elasticsearch uses a Docker-managed secret for its superuser password, while the Python application uses a dedicated API key.

**Important:** Compose configuration validation may require other variables referenced by the Compose file to be set. Use the actual variables required by the current Compose configuration.

### Required secret files

Passwords for PostgreSQL and Kafka are stored in local files under `secrets/`, not directly in `.env`.

The following secret files are required:

| File | Purpose |
|---|---|
| `secrets/postgres_password.txt` | PostgreSQL password |
| `secrets/kafka_broker_password.txt` | Kafka broker-to-broker authentication |
| `secrets/kafka_admin_password.txt` | Kafka administration and initialization |
| `secrets/kafka_client_password.txt` | Guardian application client authentication |

Create these files locally if they do not already exist.

Generate a hexadecimal password with:

```bash
openssl rand -hex 32
```

Use a different password for each Kafka account. Kafka passwords must contain only hexadecimal characters and must not be empty.

Never commit the `secrets/` directory or share its contents. The directory must be excluded by `.gitignore`.

**Important:** If PostgreSQL has already initialized its data volume, changing `secrets/postgres_password.txt` does not automatically change the password stored in PostgreSQL. Keep the existing password unless you intentionally update the database credentials too.

### Elasticsearch secret and certificate files

The Elasticsearch setup also uses the following local files:

| File | Purpose |
|---|---|
| `secrets/elasticsearch_password.txt` | Elasticsearch built-in `elastic` user password |
| `secrets/elasticsearch_healthcheck_header.txt` | API-key authorization header for the healthcheck |
| `secrets/elasticsearch_guardian_logs_api_key.txt` | Dedicated API key used by the Python application |
| `certs/http/ca.crt` | CA certificate used by the Python application to verify Elasticsearch TLS |

The Elasticsearch HTTP certificate and private key are stored under `certs/http/`. The private CA material is stored separately under `private-ca/`.

These files must be generated or provisioned locally. Do not commit passwords, API keys, private keys, or certificates to Git.

The Docker secret initialization service copies the Elasticsearch password and healthcheck authorization header into a Docker-managed volume. It does not generate the application API key or TLS certificates.

### Git protection

The following paths must remain excluded from Git:

- `.env`
- `secrets/`
- `certs/`
- `private-ca/`
- `cert-work/`

Verify ignored files before committing:

```powershell
git check-ignore .env
git check-ignore secrets/elasticsearch_password.txt
git check-ignore secrets/elasticsearch_guardian_logs_api_key.txt
git check-ignore certs/http/ca.crt
```

## 3. PostgreSQL

The database uses the `postgres:16-alpine` image.

### Start PostgreSQL

```bash
docker compose up -d postgres
```

PostgreSQL listens on `127.0.0.1:5432` on the host and stores its data in the persistent `postgres_data` volume.

### Password configuration

PostgreSQL uses the password stored in `secrets/postgres_password.txt`. The Compose configuration reads it through the Docker secret `postgres_password`.

Do not set `POSTGRES_PASSWORD` in `.env` for this configuration. The PostgreSQL password is supplied through the secret file.

The application reads its database connection from the `GUARDIAN_DATABASE_URL` variable.

- **From the host:** connect to `127.0.0.1:5432`.
- **From another Compose service:** connect to `postgres:5432`.

Use the configured PostgreSQL username and database name, along with the password stored locally in `secrets/postgres_password.txt`, when constructing the connection URL. Do not commit real credentials to Git.

If the password contains special URL characters, percent-encode them when constructing the URL.

PostgreSQL initializes its user and database when the data volume is empty. Changing the initialization settings later does not automatically update an existing database password.

**Warning:** `docker compose down -v` deletes persistent volumes and can permanently remove database data. Use it only when you intentionally want to delete that data.

### Making a service wait for PostgreSQL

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

## 4. Kafka Cluster

The Kafka infrastructure uses `apache/kafka:4.3.1` in KRaft mode. KRaft allows Kafka to manage cluster metadata without a separate ZooKeeper service.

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

First, create the required secret files described in Section 2 and configure the required environment variables.

Start the services:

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

The initialization service waits for Kafka to become available, creates the topics if they do not exist, and configures application permissions. It exits after successful initialization.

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

The initialization script configures the following permissions for the `guardian` application account:

- `Read` and `Describe` on `telemetry-ingest`.
- `Read` and `Describe` on `video-frames-ingest`.
- `Write` and `Describe` on `spatial-anomalies`.
- `Read` on the `guardian-processor` consumer group.

The `broker` and `admin` accounts are configured as Kafka superusers.

**Note:** If the cluster was initialized previously with broader permissions, inspect existing Kafka ACLs and remove obsolete permissions carefully. Updating the initialization script does not automatically remove ACLs already stored in Kafka.

### Connect from the host

Use these bootstrap servers for applications running on the host:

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

Replace `<KAFKA_CLIENT_PASSWORD>` with the value stored locally in `secrets/kafka_client_password.txt`. Do not commit real passwords or credentials to Git.

**Security note:** `SASL_PLAINTEXT` provides authentication but does not encrypt network traffic. For production or untrusted networks, configure TLS and use `SASL_SSL`.

## 5. Log Storage (Elasticsearch)

The project uses Elasticsearch `8.19.24` to store application logs.

### Security configuration

- Elasticsearch HTTP communication uses TLS.
- The HTTP certificate is signed by a local Certificate Authority (CA).
- The `elastic` superuser password is stored in a Docker-managed secret volume.
- A dedicated API key is used by the Python application instead of the `elastic` superuser.
- The application API key has only the `index` privilege on the `guardian-logs` index.
- A separate API key with the `monitor` privilege is used by the Elasticsearch healthcheck.
- The Elasticsearch healthcheck verifies cluster health and accepts `yellow` status, which is appropriate for a single-node cluster.
- Elasticsearch is attached to an explicit internal Docker network.
- The Elasticsearch host port is bound to `127.0.0.1:9200`.
- Elasticsearch data is stored in the persistent `elasticsearch_data` volume.

Secret files, certificates, and private CA files must never be committed to Git.

### Initial secret setup

Create the required local Elasticsearch secret files:

- `secrets/elasticsearch_password.txt`
- `secrets/elasticsearch_healthcheck_header.txt`

Initialize the Docker-managed secret volume:

```powershell
docker compose --profile setup run --rm elasticsearch-secrets-init
```

Start Elasticsearch:

```powershell
docker compose up -d elasticsearch
```

Check its status:

```powershell
docker compose ps elasticsearch
```

The container should report as healthy.

### TLS certificates

The Elasticsearch HTTP certificate is signed by a local CA.

The certificate includes the required DNS and IP Subject Alternative Names:

- `elasticsearch`
- `localhost`
- `127.0.0.1`

The Python application uses `certs/http/ca.crt` to verify the Elasticsearch server certificate.

Do not disable TLS certificate verification or use `--insecure` in normal application communication.

Certificates have an expiration date and must be renewed before they expire. After certificate renewal, restart Elasticsearch and verify the connection again.

Keep the private CA key and Elasticsearch HTTP private key protected and outside Git.

### Python application configuration

The Python application currently runs directly from the host rather than as a Compose service.

When running it from the project directory in PowerShell, configure these environment variables:

```powershell
$env:GUARDIAN_ELASTICSEARCH_URL = "https://localhost:9200"
$env:ELASTICSEARCH_API_KEY_FILE = (Resolve-Path ".\secrets\elasticsearch_guardian_logs_api_key.txt").Path
$env:ELASTICSEARCH_CA_CERT = (Resolve-Path ".\certs\http\ca.crt").Path
```

The application uses the dedicated API key stored in the specified file. It does not need the Elasticsearch superuser password.

The CA certificate is used to verify the Elasticsearch server certificate. Do not disable certificate verification.

Set the logging level when testing log delivery:

```powershell
$env:GUARDIAN_LAYER_LOG = "INFO"
```

These environment variables are scoped to the current PowerShell session. Configure them again in a new terminal session before running the application.

### Index permissions

The application API key has permission to index documents in `guardian-logs`.

The index must therefore be created by an administrator before the application sends its first log event. The application API key does not have index-creation or cluster-management privileges.

The API key is restricted to the `index` privilege on `guardian-logs`. It cannot perform cluster-health checks or use the Elasticsearch superuser permissions.

### Connection addresses

- **Python application running on the host:** `https://localhost:9200`
- **A service running inside the Elasticsearch Docker network:** `https://elasticsearch:9200`, provided it is attached to that network and configured to trust the CA certificate.

The Python application must use the host address while it runs outside Docker. Do not attach unrelated Compose services to the Elasticsearch network.

### Verification

Check the Elasticsearch container:

```powershell
docker compose ps elasticsearch
```

Check cluster health using the authenticated administrator account and trusted CA certificate:

```powershell
curl.exe --ssl-no-revoke --cacert ".\certs\http\ca.crt" --user elastic "https://localhost:9200/_cluster/health?pretty"
```

Enter the password when prompted.

The application logger can be tested using a logger under the `guardian_layer` namespace:

```powershell
uv run python -c "import logging; from guardian_layer.utils import get_logger; logger = get_logger('guardian_layer.integration_test'); logger.info('Guardian Elasticsearch TLS integration test'); logging.shutdown(); print('Logger test finished.')"
```

Search for the test event in the `guardian-logs` index to verify that the application log was stored successfully.

Logs are sent asynchronously to Elasticsearch. The application uses its dedicated API key and verifies the server certificate using the configured CA file.

### Elasticsearch resource and reliability configuration

The Elasticsearch Compose service includes:

- A container memory limit of `6g`.
- A Java heap configuration of `-Xms3g -Xmx3g`.
- A `nofile` ulimit of `65535`.
- Restart policy `unless-stopped`.
- Docker JSON log rotation with a maximum size of `10m` and three retained files.
- A pinned Elasticsearch image version.

The current configuration does not enable `bootstrap.memory_lock`, so a `memlock` ulimit is not required. If memory locking is enabled later, configure the appropriate host and container limits.

The 3 GB Java heap must be reviewed against application profiling and workload testing. Do not change it arbitrarily.

Monitor Elasticsearch disk usage and container memory. Set up an operational alert before available disk capacity becomes critical.

### Important notes

- Python does not automatically load `.env` files; export the required environment variables before launching the application.
- Never commit passwords, API keys, private keys, or generated certificates.
- Keep the Elasticsearch version explicitly pinned in Docker Compose.
- Review Elastic security advisories and supported release information before updating the pinned version.
- Renew TLS certificates before expiration.
- Monitor persistent data volume capacity and Elasticsearch health.

## 6. Tests and Validation

### Run the infrastructure tests

```bash
uv run pytest tests/infra/test_compose.py -q
```

### Run the complete test suite

```bash
uv run pytest tests -v
```

### Incoming sensor verification

`BufferManager.add` and `BufferManager.create` verify readings before they enter a buffer. Rejected readings return all validation failures and are logged with the sensor ID, type, and reason; repeated log messages for the same sensor are rate-limited.

Readings outside their physical or declared sensor range are buffered with an `out_of_range` quality flag for downstream anomaly handling.

General checks require finite values and supplied ranges, increasing bounds when both are present, non-blank sensor/cluster/unit fields, a non-future timestamp, a non-negative packet order, and valid paired coordinates. A single declared range bound is allowed.

Incoming types are `water_level`, `power_load`, and `air_quality`; unknown types are rejected. `water_level` uses unit `cm` and physical bounds 0–300. Type-specific rules for `power_load` and `air_quality` are not configured yet.

To add or update a rule, add the type to `SensorType` in `src/guardian_layer/utils/schema.py` and add its unit and physical bounds to `SENSOR_RULES` in `src/guardian_layer/utils/sensor_verification.py`.

### Validate the Docker Compose configuration

```bash
docker compose config --quiet
```
## 7. Data and Security Notes

- Never commit `.env` or files containing real credentials.
- Keep the existing PostgreSQL password consistent with the password stored in its initialized database.
- Keep separate credentials for Kafka broker, administrator, and application accounts.
- Remember that `SASL_PLAINTEXT` does not encrypt Kafka traffic.
- Do not expose local Elasticsearch or PostgreSQL ports to untrusted networks.
- Protect the Elasticsearch CA private key and HTTP private key.
- Use the dedicated Elasticsearch application API key instead of the `elastic` superuser for application logging.
- Monitor Elasticsearch disk usage, memory, and cluster health.
- Renew certificates before they expire.
- Do not use `docker compose down -v` unless you intentionally want to delete persistent data.
- Verify authentication, topic permissions, log delivery, and broker failover in a running environment before treating the stack as production-ready.
