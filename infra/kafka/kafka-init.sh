#!/bin/sh
set -eu
umask 077

read_secret() {
  secret_file="$1"
  # Strip CR/LF so Windows-created secret files still validate as hex.
  secret_value="$(tr -d '\r\n' < "$secret_file")"

  # Hexadecimal passwords avoid JAAS quoting and backslash problems.
  case "$secret_value" in
    ''|*[!0123456789abcdefABCDEF]*)
      echo "ERROR: $secret_file must contain a non-empty hexadecimal password." >&2
      exit 1
      ;;
  esac

  printf '%s' "$secret_value"
}

ADMIN_PASSWORD_FILE="${KAFKA_ADMIN_PASSWORD_FILE:-/run/secrets/kafka_admin_password}"
CA_CERT_FILE="${KAFKA_SSL_CA_LOCATION:-/etc/kafka/secrets/ca.crt}"
ADMIN_PASSWORD="$(read_secret "$ADMIN_PASSWORD_FILE")"

ADMIN_CONFIG=/tmp/kafka-admin.properties
trap 'rm -f "$ADMIN_CONFIG"' EXIT
trap 'rm -f "$ADMIN_CONFIG"; exit 1' HUP INT TERM

cat > "$ADMIN_CONFIG" <<PROPERTIES
security.protocol=SASL_SSL
ssl.truststore.type=PEM
ssl.truststore.location=${CA_CERT_FILE}
sasl.mechanism=PLAIN
sasl.jaas.config=org.apache.kafka.common.security.plain.PlainLoginModule required username="admin" password="${ADMIN_PASSWORD}";
PROPERTIES

unset ADMIN_PASSWORD

BOOTSTRAP="${KAFKA_BOOTSTRAP:-kafka-1:19094}"
CHECK_BROKERS="$(printf '%s' "${KAFKA_CHECK_BROKERS:-kafka-1:19094 kafka-2:19094 kafka-3:19094}" | tr ',' ' ')"
REPLICATION_FACTOR="${KAFKA_REPLICATION_FACTOR:-3}"
MIN_ISR="${KAFKA_MIN_INSYNC_REPLICAS:-2}"
MAX_ATTEMPTS=60

echo "Waiting for Kafka brokers ($CHECK_BROKERS)..."
attempt=0

while :; do
  ready=true

  for broker in $CHECK_BROKERS; do
    if ! /opt/kafka/bin/kafka-broker-api-versions.sh \
      --bootstrap-server "$broker" \
      --command-config "$ADMIN_CONFIG" \
      >/dev/null 2>&1; then
      ready=false
      break
    fi
  done

  if [ "$ready" = true ]; then
    break
  fi

  attempt=$((attempt + 1))
  if [ "$attempt" -ge "$MAX_ATTEMPTS" ]; then
    echo "ERROR: Kafka brokers ($CHECK_BROKERS) did not become ready within 5 minutes." >&2
    exit 1
  fi

  sleep 5
done

echo "All target Kafka broker endpoints respond."

create_topic() {
  topic="$1"
  partitions="$2"

  /opt/kafka/bin/kafka-topics.sh \
    --bootstrap-server "$BOOTSTRAP" \
    --command-config "$ADMIN_CONFIG" \
    --create --if-not-exists \
    --topic "$topic" \
    --partitions "$partitions" \
    --replication-factor "$REPLICATION_FACTOR"
}

set_topic_config() {
  topic="$1"
  config="$2"

  /opt/kafka/bin/kafka-configs.sh \
    --bootstrap-server "$BOOTSTRAP" \
    --command-config "$ADMIN_CONFIG" \
    --alter \
    --entity-type topics \
    --entity-name "$topic" \
    --add-config "$config"
}

echo "Creating active topics if needed..."
create_topic telemetry-ingest 6
create_topic telemetry-validated 6
create_topic telemetry-dlq 3
create_topic devices-metadata 3
create_topic telemetry-anomaly 3
create_topic telemetry-confirmation 6
create_topic model-verification 6

echo "Applying topic configurations..."
set_topic_config telemetry-ingest \
  "retention.ms=604800000,retention.bytes=1073741824,segment.bytes=104857600,compression.type=lz4,min.insync.replicas=${MIN_ISR}"

set_topic_config telemetry-validated \
  "retention.ms=604800000,retention.bytes=1073741824,segment.bytes=104857600,compression.type=lz4,min.insync.replicas=${MIN_ISR}"

set_topic_config telemetry-dlq \
  "retention.ms=2592000000,retention.bytes=268435456,segment.bytes=67108864,compression.type=lz4,min.insync.replicas=${MIN_ISR}"

set_topic_config devices-metadata \
  "cleanup.policy=compact,segment.bytes=67108864,compression.type=lz4,min.insync.replicas=${MIN_ISR}"

set_topic_config telemetry-anomaly \
  "retention.ms=604800000,retention.bytes=268435456,segment.bytes=67108864,compression.type=lz4,min.insync.replicas=${MIN_ISR}"

set_topic_config telemetry-confirmation \
  "retention.ms=604800000,retention.bytes=134217728,segment.bytes=67108864,compression.type=lz4,min.insync.replicas=${MIN_ISR}"

set_topic_config model-verification \
  "retention.ms=604800000,retention.bytes=268435456,segment.bytes=67108864,compression.type=lz4,min.insync.replicas=${MIN_ISR}"

if [ "${PRUNE_DEAD_TOPICS:-false}" = "true" ]; then
  echo "Pruning dead topics and stale ACLs if present..."
  for dead_topic in video-frames-ingest brain.events guardian-events "telemetry-confirmation,guardian-events"; do
    /opt/kafka/bin/kafka-acls.sh \
      --bootstrap-server "$BOOTSTRAP" \
      --command-config "$ADMIN_CONFIG" \
      --remove --force \
      --topic "$dead_topic" >/dev/null 2>&1 || true
  done
  for dead_topic in video-frames-ingest brain.events; do
    /opt/kafka/bin/kafka-topics.sh \
      --bootstrap-server "$BOOTSTRAP" \
      --command-config "$ADMIN_CONFIG" \
      --delete --if-exists \
      --topic "$dead_topic" >/dev/null 2>&1 || true
  done
fi

echo "Granting Guardian input-topic permissions..."
for topic in telemetry-ingest devices-metadata telemetry-validated; do
  /opt/kafka/bin/kafka-acls.sh \
    --bootstrap-server "$BOOTSTRAP" \
    --command-config "$ADMIN_CONFIG" \
    --add \
    --allow-principal User:guardian \
    --operation Read \
    --operation Describe \
    --topic "$topic"
done

echo "Granting Guardian output-topic permissions..."
for topic in telemetry-validated telemetry-dlq telemetry-anomaly telemetry-confirmation model-verification; do
  /opt/kafka/bin/kafka-acls.sh \
    --bootstrap-server "$BOOTSTRAP" \
    --command-config "$ADMIN_CONFIG" \
    --add \
    --allow-principal User:guardian \
    --operation Write \
    --operation Describe \
    --topic "$topic"
done

echo "Granting Guardian consumer-group permissions..."
/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --add \
  --allow-principal User:guardian \
  --operation Read \
  --group guardian-processor \
  --resource-pattern-type PREFIXED

/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --add \
  --allow-principal User:guardian \
  --operation Read \
  --group raw-ingestor

# action_taker only reads: it must never get Write on any topic
echo "Granting action_taker read permissions..."
for topic in telemetry-dlq telemetry-anomaly; do
  /opt/kafka/bin/kafka-acls.sh \
    --bootstrap-server "$BOOTSTRAP" \
    --command-config "$ADMIN_CONFIG" \
    --add \
    --allow-principal User:action_taker \
    --operation Read \
    --operation Describe \
    --topic "$topic"
done

/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --add \
  --allow-principal User:action_taker \
  --operation Read \
  --group action-taker-processor

echo "Granting twin permissions..."
/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --add \
  --allow-principal User:twin \
  --operation Write \
  --operation Describe \
  --topic telemetry-ingest

/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --add \
  --allow-principal User:twin \
  --operation Read \
  --operation Describe \
  --topic telemetry-confirmation

/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --add \
  --allow-principal User:twin \
  --operation Read \
  --group twin-processor

echo "Granting brain permissions..."
for topic in telemetry-validated telemetry-confirmation; do
  /opt/kafka/bin/kafka-acls.sh \
    --bootstrap-server "$BOOTSTRAP" \
    --command-config "$ADMIN_CONFIG" \
    --add \
    --allow-principal User:brain \
    --operation Read \
    --operation Describe \
    --topic "$topic"
done

/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --add \
  --allow-principal User:brain \
  --operation Read \
  --group brain-processor

echo "Granting broadcast permissions..."
/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --add \
  --allow-principal User:broadcast \
  --operation Write \
  --operation Describe \
  --topic devices-metadata

echo "Verifying topic partition replication..."
/opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --describe

echo "Kafka topic configurations and Guardian ACLs applied."

echo "Current ACLs:"
/opt/kafka/bin/kafka-acls.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config "$ADMIN_CONFIG" \
  --list
