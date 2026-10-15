#!/bin/sh
set -eu
umask 077

: "${KAFKA_ADMIN_PASSWORD:?KAFKA_ADMIN_PASSWORD is required}"

cat > /tmp/kafka-admin.properties <<PROPERTIES
security.protocol=SASL_PLAINTEXT
sasl.mechanism=PLAIN
sasl.jaas.config=org.apache.kafka.common.security.plain.PlainLoginModule required username="admin" password="${KAFKA_ADMIN_PASSWORD}";
PROPERTIES

BOOTSTRAP="kafka-1:19094"

echo "Waiting for the Kafka cluster..."
attempt=0
until /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server "$BOOTSTRAP" \
  --command-config /tmp/kafka-admin.properties \
  --list >/dev/null 2>&1
do
  attempt=$((attempt + 1))
  if [ "$attempt" -ge 60 ]; then
    echo "Kafka did not become ready after 5 minutes." >&2
    exit 1
  fi
  sleep 5
done

echo "Creating replicated topics..."
/opt/kafka/bin/kafka-topics.sh --bootstrap-server "$BOOTSTRAP" \
  --command-config /tmp/kafka-admin.properties \
  --create --if-not-exists --topic telemetry-ingest \
  --partitions 6 --replication-factor 3

/opt/kafka/bin/kafka-topics.sh --bootstrap-server "$BOOTSTRAP" \
  --command-config /tmp/kafka-admin.properties \
  --create --if-not-exists --topic video-frames-ingest \
  --partitions 4 --replication-factor 3

/opt/kafka/bin/kafka-topics.sh --bootstrap-server "$BOOTSTRAP" \
  --command-config /tmp/kafka-admin.properties \
  --create --if-not-exists --topic spatial-anomalies \
  --partitions 3 --replication-factor 3

echo "Granting the guardian service permission to publish..."
for topic in telemetry-ingest video-frames-ingest spatial-anomalies
do
  /opt/kafka/bin/kafka-acls.sh --bootstrap-server "$BOOTSTRAP" \
    --command-config /tmp/kafka-admin.properties \
    --add --allow-principal User:guardian \
    --operation Write --operation Describe --topic "$topic"
done

echo "Kafka topics and producer ACLs are configured."
