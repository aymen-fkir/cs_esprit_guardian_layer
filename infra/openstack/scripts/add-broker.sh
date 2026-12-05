#!/usr/bin/env bash
# Create and deploy a new Kafka broker on OpenStack on the fly (KRaft dynamic broker join).
# Usage: bash infra/openstack/scripts/add-broker.sh <node_id> [flavor_name] [--rebalance]
# Example: bash infra/openstack/scripts/add-broker.sh 4 --rebalance
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <node_id> [flavor_name] [--rebalance]" >&2
  exit 1
fi

NODE_ID="$1"
shift
FLAVOR_OVERRIDE=""
REBALANCE=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rebalance)
      REBALANCE=true
      shift
      ;;
    *)
      FLAVOR_OVERRIDE="$1"
      shift
      ;;
  esac
done

if ! [[ "$NODE_ID" =~ ^[0-9]+$ ]] || [[ "$NODE_ID" -lt 4 ]] || [[ "$NODE_ID" -gt 16 ]]; then
  echo "ERROR: node_id must be an integer between 4 and 16 (nodes 1-3 are the initial KRaft quorum)." >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
TF_DIR="$ROOT_DIR/infra/openstack/terraform"
TFVARS="$TF_DIR/terraform.tfvars"
ANSIBLE_DIR="$ROOT_DIR/infra/openstack/ansible"

export PATH="$HOME/.local/bin:$PATH"
export OS_CLIENT_CONFIG_FILE="$ROOT_DIR/secrets/openstack_provider/cloud.yaml"
export OS_CLOUD="${OS_CLOUD:-felcloud}"

python3 - "$TFVARS" "$NODE_ID" "$FLAVOR_OVERRIDE" <<'PY'
import re
import sys
from pathlib import Path

tfvars_path = Path(sys.argv[1])
node_id = sys.argv[2]
flavor = sys.argv[3]

text = tfvars_path.read_text(encoding="utf-8")
if re.search(rf'^\s*"{re.escape(node_id)}"\s*=', text, re.MULTILINE):
    print(f"Broker {node_id} already present in {tfvars_path}, continuing idempotently.")
    sys.exit(0)

entry = f'  "{node_id}" = {{ role = "broker"' + (f', flavor_name = "{flavor}"' if flavor else "") + ' }\n'
m = re.search(r'(brokers\s*=\s*\{.*?\n)(\})', text, re.DOTALL)
if not m:
    raise SystemExit(f"Could not find brokers map in {tfvars_path}")

updated = text[:m.end(1)] + entry + text[m.start(2):]
tfvars_path.write_text(updated, encoding="utf-8")
print(f"Added broker {node_id} to {tfvars_path}")
PY

echo "1/5 Applying Terraform for new broker kafka-$NODE_ID..."
terraform -chdir="$TF_DIR" apply -auto-approve

echo "2/5 Generating TLS certificate for kafka-$NODE_ID using persistent CA..."
bash "$ROOT_DIR/infra/openstack/scripts/manage-certs.sh"

echo "3/5 Waiting for SSH readiness on kafka-$NODE_ID via gateway..."
ANSIBLE_CONFIG="$ANSIBLE_DIR/ansible.cfg" \
  ansible -i "$ANSIBLE_DIR/inventory/hosts.yml" "kafka-$NODE_ID" \
  -m wait_for_connection -a "timeout=180"

echo "4/5 Updating gateway L4 routes and deploying Podman broker kafka-$NODE_ID..."
ANSIBLE_CONFIG="$ANSIBLE_DIR/ansible.cfg" \
  ansible-playbook -i "$ANSIBLE_DIR/inventory/hosts.yml" \
  "$ANSIBLE_DIR/playbooks/deploy_brokers.yml" \
  --limit "kafka_gateway,kafka-$NODE_ID"

echo "5/5 Refreshing local Kafka UI..."
bash "$ROOT_DIR/infra/openstack/scripts/render-kafka-ui.sh"

if [[ "$REBALANCE" == "true" ]]; then
  echo "Rebalancing existing topic partitions across all active brokers..."
  bash "$ROOT_DIR/infra/openstack/scripts/rebalance-brokers.sh"
fi

echo "Broker kafka-$NODE_ID successfully deployed and joined the cluster!"
