#!/bin/sh
set -eu

: "${KAFKA_BROKER_PASSWORD:?KAFKA_BROKER_PASSWORD is required}"
: "${KAFKA_ADMIN_PASSWORD:?KAFKA_ADMIN_PASSWORD is required}"
: "${KAFKA_CLIENT_PASSWORD:?KAFKA_CLIENT_PASSWORD is required}"

umask 077
cat > /tmp/kafka_server_jaas.conf <<JAAS
KafkaServer {
  org.apache.kafka.common.security.plain.PlainLoginModule required
  username="broker"
  password="${KAFKA_BROKER_PASSWORD}"
  user_broker="${KAFKA_BROKER_PASSWORD}"
  user_admin="${KAFKA_ADMIN_PASSWORD}"
  user_guardian="${KAFKA_CLIENT_PASSWORD}";
};
KafkaClient {
  org.apache.kafka.common.security.plain.PlainLoginModule required
  username="broker"
  password="${KAFKA_BROKER_PASSWORD}";
};
JAAS

export KAFKA_OPTS="${KAFKA_OPTS:-} -Djava.security.auth.login.config=/tmp/kafka_server_jaas.conf"
exec /etc/kafka/docker/launch
