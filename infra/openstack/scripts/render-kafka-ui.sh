#!/usr/bin/env bash
# Render secrets/kafka-ui-openstack.yml from Terraform inventory and start/refresh local Docker Kafka UI.
# Usage: bash infra/openstack/scripts/render-kafka-ui.sh [--no-up]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
INVENTORY_JSON="$ROOT_DIR/secrets/openstack_provider/cluster_inventory.json"
ADMIN_PASS_FILE="$ROOT_DIR/secrets/kafka_admin_password.txt"
UI_CONFIG_OUT="$ROOT_DIR/secrets/kafka-ui-openstack.yml"

if [[ ! -f "$INVENTORY_JSON" ]]; then
  echo "ERROR: Missing $INVENTORY_JSON. Run terraform apply first." >&2
  exit 1
fi
if [[ ! -f "$ADMIN_PASS_FILE" ]]; then
  echo "ERROR: Missing $ADMIN_PASS_FILE." >&2
  exit 1
fi

BOOTSTRAP_EXT="$(jq -r '.bootstrap_external' "$INVENTORY_JSON")"
ADMIN_PASS="$(tr -d '\r\n' < "$ADMIN_PASS_FILE")"

umask 077
cat > "$UI_CONFIG_OUT" <<EOF
kafka:
  clusters:
    - name: guardian-openstack
      bootstrapServers: ${BOOTSTRAP_EXT}
      properties:
        security.protocol: SASL_SSL
        ssl.truststore.type: PEM
        ssl.truststore.location: /etc/kafka/secrets/ca.crt
        sasl.mechanism: PLAIN
        sasl.jaas.config: org.apache.kafka.common.security.plain.PlainLoginModule required username="admin" password="${ADMIN_PASS}";
EOF
chmod 644 "$UI_CONFIG_OUT"
echo "Generated $UI_CONFIG_OUT pointing to $BOOTSTRAP_EXT"

if [[ "${1:-}" != "--no-up" ]]; then
  docker compose -f "$ROOT_DIR/compose/services/compose.kafka-ui-openstack.yml" up -d --force-recreate kafka-ui
  echo "Kafka UI running locally at http://127.0.0.1:${KAFKA_UI_PORT:-8080}"
fi
