#!/usr/bin/env bash
# Rebalance existing Kafka topic partitions across all active OpenStack brokers.
# Usage:
#   bash infra/openstack/scripts/rebalance-brokers.sh [--dry-run] [--brokers 1,2,3,4]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
INVENTORY_JSON="$ROOT_DIR/secrets/openstack_provider/cluster_inventory.json"
SSH_KEY="$ROOT_DIR/secrets/openstack_provider/kafka_ssh_key"
DRY_RUN=false
BROKER_LIST=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --brokers)
      BROKER_LIST="${2:-}"
      shift 2
      ;;
    *)
      echo "Usage: $0 [--dry-run] [--brokers 1,2,3,4]" >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "$INVENTORY_JSON" ]]; then
  echo "ERROR: Missing $INVENTORY_JSON. Run terraform apply first." >&2
  exit 1
fi
if [[ ! -f "$SSH_KEY" ]]; then
  echo "ERROR: Missing SSH key $SSH_KEY." >&2
  exit 1
fi

GW_IP="$(jq -r '.gateway_floating_ip' "$INVENTORY_JSON")"
FIRST_BROKER_IP="$(jq -r '.brokers | to_entries | sort_by(.value.node_id) | .[0].value.private_ip' "$INVENTORY_JSON")"
if [[ -z "$BROKER_LIST" ]]; then
  BROKER_LIST="$(jq -r '[.brokers[].node_id] | sort | map(tostring) | join(",")' "$INVENTORY_JSON")"
fi

echo "Rebalancing user topics across brokers [$BROKER_LIST] via $FIRST_BROKER_IP (dry_run=$DRY_RUN)..."

PROXY_CMD="ssh -i $SSH_KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -W %h:%p ubuntu@$GW_IP"

ssh -i "$SSH_KEY" \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  -o ProxyCommand="$PROXY_CMD" \
  "ubuntu@$FIRST_BROKER_IP" \
  "sudo BROKER_LIST='$BROKER_LIST' FIRST_BROKER_IP='$FIRST_BROKER_IP' DRY_RUN='$DRY_RUN' bash -s" <<'REMOTE'
set -euo pipefail

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

ADMIN_PASS="$(tr -d '\r\n' < /opt/guardian-kafka/secrets/kafka_admin_password.txt)"
cat > "$TMP_DIR/admin.properties" <<EOF
security.protocol=SASL_SSL
ssl.truststore.type=PEM
ssl.truststore.location=/etc/kafka/secrets/ca.crt
sasl.mechanism=PLAIN
sasl.jaas.config=org.apache.kafka.common.security.plain.PlainLoginModule required username="admin" password="${ADMIN_PASS}";
EOF
chmod 600 "$TMP_DIR/admin.properties"

TOPICS_JSON="$TMP_DIR/topics-to-move.json"
PROPOSED_JSON="$TMP_DIR/reassignment.json"
GEN_OUT="$TMP_DIR/generate.out"

mapfile -t TOPICS < <(
  podman exec -i kafka-broker /opt/kafka/bin/kafka-topics.sh \
    --bootstrap-server "${FIRST_BROKER_IP}:19094" \
    --command-config /dev/stdin \
    --list < "$TMP_DIR/admin.properties" | grep -v '^__' | sort
)

if [[ "${#TOPICS[@]}" -eq 0 ]]; then
  echo "No user topics found to rebalance."
  exit 0
fi

python3 - "$TOPICS_JSON" "${TOPICS[@]}" <<'PY'
import json
import sys

out_path = sys.argv[1]
topics = [{"topic": t} for t in sys.argv[2:]]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"topics": topics, "version": 1}, f, indent=2)
PY

podman cp "$TMP_DIR/admin.properties" kafka-broker:/tmp/rebalance-admin.properties
podman cp "$TOPICS_JSON" kafka-broker:/tmp/topics-to-move.json
trap 'podman exec kafka-broker rm -f /tmp/rebalance-admin.properties /tmp/topics-to-move.json /tmp/reassignment.json >/dev/null 2>&1 || true; rm -rf "$TMP_DIR"' EXIT

podman exec kafka-broker /opt/kafka/bin/kafka-reassign-partitions.sh \
  --bootstrap-server "${FIRST_BROKER_IP}:19094" \
  --command-config /tmp/rebalance-admin.properties \
  --topics-to-move-json-file /tmp/topics-to-move.json \
  --broker-list "$BROKER_LIST" \
  --generate > "$GEN_OUT"

python3 - "$GEN_OUT" "$PROPOSED_JSON" <<'PY'
import sys

text = open(sys.argv[1], encoding="utf-8").read()
marker = "Proposed partition reassignment configuration"
idx = text.find(marker)
if idx == -1:
    raise SystemExit(f"Unexpected --generate output:\n{text}")
proposed = text[idx + len(marker):].strip()
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(proposed + "\n")
print("Proposed reassignment plan:")
print(proposed)
PY

if [[ "$DRY_RUN" == "true" ]]; then
  echo "Dry-run complete; no partitions moved."
  exit 0
fi

podman cp "$PROPOSED_JSON" kafka-broker:/tmp/reassignment.json

echo "Executing partition reassignment..."
podman exec kafka-broker /opt/kafka/bin/kafka-reassign-partitions.sh \
  --bootstrap-server "${FIRST_BROKER_IP}:19094" \
  --command-config /tmp/rebalance-admin.properties \
  --reassignment-json-file /tmp/reassignment.json \
  --execute

echo "Waiting for reassignment verification..."
for attempt in $(seq 1 30); do
  verify_out="$(
    podman exec kafka-broker /opt/kafka/bin/kafka-reassign-partitions.sh \
      --bootstrap-server "${FIRST_BROKER_IP}:19094" \
      --command-config /tmp/rebalance-admin.properties \
      --reassignment-json-file /tmp/reassignment.json \
      --verify
  )"
  if ! printf '%s\n' "$verify_out" | grep -q "is still in progress"; then
    printf '%s\n' "$verify_out"
    echo "Partition rebalance complete!"
    exit 0
  fi
  sleep 2
done

echo "WARNING: Reassignment still in progress after 60s; check --verify manually." >&2
exit 1
REMOTE
