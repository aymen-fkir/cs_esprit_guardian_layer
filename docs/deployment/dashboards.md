# Dashboards and endpoints

## Grafana

| Item | Value |
|---|---|
| URL | `http://localhost:3000` |
| Credentials | user `admin`, password `GF_SECURITY_ADMIN_PASSWORD` |
| Dashboard | `infra/grafana/dashboards/guardian-monitoring.json` — 24 panels in three sections: **1 · Server logs**, **2 · Model verdicts**, **3 · Sensors** |
| Provisioning | `infra/grafana/provisioning/datasources.dev.yml`, `infra/grafana/entrypoint.sh` |
| Dev datasources | local PostgreSQL + local Elasticsearch `guardian-logs` |
| Prod datasources | Supabase Postgres session pooler + Aiven OpenSearch `logs-*` |

Useful panels from the review fixes: "Logs by level" pie chart, "Top containers", time range
starting 2004, 30 s refresh, SQL panels, and handling of `cluster_id = __all_clusters__`.

## InfluxDB

| Item | Value |
|---|---|
| URL | `http://localhost:8086` |
| Org / bucket | `guardian` / `telemetry` |
| Measurement | `sensor_reading` |
| Dashboard | `infra/influxdb/dashboards/guardian-telemetry.yml` |
| Provisioning | `scripts/provision-influxdb-dashboard.sh` |

## Kafka UI

| Item | Value |
|---|---|
| URL | `http://localhost:8080` |
| Credentials | user `admin`, password `secrets/kafka_admin_password.txt` |
| Config | `secrets/kafka-ui-config.yml` (generated) |

A separate project `compose/services/compose.kafka-ui-openstack.yml` points the UI at the
externally deployed brokers.

## Flink

| Item | Value |
|---|---|
| JobManager UI | `http://localhost:8081` |
| Shows | topology, job overview, TaskManager slots, checkpoints |

## Elasticsearch / OpenSearch

| Item | Value |
|---|---|
| Elasticsearch (dev) | `http://localhost:9200`, user `elastic`, password `ELASTIC_PASSWORD`, index `guardian-logs` |
| OpenSearch local (dev) | `https://localhost:9201`, separate Compose project |
| OpenSearch (prod) | Aiven endpoint; index groups `logs-*` — see [OpenSearch logging](../devops/opensearch-logging-quickref.md) |

## Related

[Observability](../architecture/observability.md) · [Compose topology](compose-topology.md) ·
[Storage](../overview/storage.md)
