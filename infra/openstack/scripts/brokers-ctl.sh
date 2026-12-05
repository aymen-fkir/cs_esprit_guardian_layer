#!/usr/bin/env bash
# Quickly turn all OpenStack Kafka brokers on/off or check status.
# Usage:
#   bash infra/openstack/scripts/brokers-ctl.sh <start|stop|restart|status> [--vms]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
ANSIBLE_DIR="$ROOT_DIR/infra/openstack/ansible"
INVENTORY_JSON="$ROOT_DIR/secrets/openstack_provider/cluster_inventory.json"
ACTION="${1:-status}"
MODE="${2:-containers}"

export PATH="$HOME/.local/bin:$PATH"

case "$ACTION" in
  start)   SVC_STATE="started" ;;
  stop)    SVC_STATE="stopped" ;;
  restart) SVC_STATE="restarted" ;;
  status)  SVC_STATE="status" ;;
  *)
    echo "Usage: $0 <start|stop|restart|status> [--vms]" >&2
    exit 1
    ;;
esac

if [[ "$MODE" == "--vms" ]]; then
  export OS_CLIENT_CONFIG_FILE="$ROOT_DIR/secrets/openstack_provider/cloud.yaml"
  export OS_CLOUD="${OS_CLOUD:-felcloud}"
  mapfile -t INSTANCE_IDS < <(jq -r '.brokers[].instance_id' "$INVENTORY_JSON")

  case "$ACTION" in
    start)
      openstack server start "${INSTANCE_IDS[@]}"
      ;;
    stop)
      openstack server stop "${INSTANCE_IDS[@]}"
      ;;
    restart)
      openstack server reboot --soft "${INSTANCE_IDS[@]}"
      ;;
    status)
      openstack server list --name "guardian-kafka" -f table
      ;;
  esac
  exit 0
fi

ANSIBLE_CONFIG="$ANSIBLE_DIR/ansible.cfg" \
  ansible-playbook -i "$ANSIBLE_DIR/inventory/hosts.yml" \
  "$ANSIBLE_DIR/playbooks/power.yml" \
  -e "broker_action=$SVC_STATE"
