#!/usr/bin/env bash
# Generate or update persistent CA and per-broker PKCS12 keystores for OpenStack Kafka brokers.
# Reads broker private IPs and external gateway IP from secrets/openstack_provider/cluster_inventory.json.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
INVENTORY_JSON="$ROOT_DIR/secrets/openstack_provider/cluster_inventory.json"
OUT_DIR="$ROOT_DIR/secrets/kafka/openstack"
FORCE=false

if [[ "${1:-}" == "--force" ]]; then
  FORCE=true
fi

if [[ ! -f "$INVENTORY_JSON" ]]; then
  echo "ERROR: Missing $INVENTORY_JSON. Run terraform apply first." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
chmod 700 "$OUT_DIR"

if [[ ! -f "$OUT_DIR/keystore_password.txt" ]]; then
  if [[ -f "$ROOT_DIR/secrets/kafka/keystore_password.txt" ]]; then
    cp "$ROOT_DIR/secrets/kafka/keystore_password.txt" "$OUT_DIR/keystore_password.txt"
  else
    openssl rand -hex 24 | tr -d '\r\n' > "$OUT_DIR/keystore_password.txt"
  fi
  chmod 600 "$OUT_DIR/keystore_password.txt"
fi

if [[ ! -f "$OUT_DIR/ca.key" || ! -f "$OUT_DIR/ca.crt" ]]; then
  echo "Generating persistent OpenStack Kafka CA in $OUT_DIR..."
  openssl req -x509 -newkey rsa:4096 -nodes -days 1825 -sha256 \
    -subj "/CN=guardian-openstack-kafka-ca" \
    -keyout "$OUT_DIR/ca.key" \
    -out "$OUT_DIR/ca.crt"
  chmod 600 "$OUT_DIR/ca.key"
  chmod 644 "$OUT_DIR/ca.crt"
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

mapfile -t BROKER_KEYS < <(jq -r '.brokers | keys[]' "$INVENTORY_JSON")

for broker_name in "${BROKER_KEYS[@]}"; do
  private_ip="$(jq -r --arg k "$broker_name" '.brokers[$k].private_ip' "$INVENTORY_JSON")"
  external_host="$(jq -r --arg k "$broker_name" '.brokers[$k].external_host' "$INVENTORY_JSON")"
  keystore_path="$OUT_DIR/$broker_name.keystore.p12"

  if [[ "$external_host" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    ext_san="IP:$external_host"
  else
    ext_san="DNS:$external_host"
  fi
  expected_san="DNS:$broker_name,DNS:localhost,IP:$private_ip,$ext_san,IP:127.0.0.1"

  needs_issue="$FORCE"
  if [[ ! -f "$keystore_path" ]]; then
    needs_issue=true
  elif [[ "$needs_issue" == "false" ]]; then
    current_san="$(
      openssl pkcs12 -in "$keystore_path" -passin "file:$OUT_DIR/keystore_password.txt" -clcerts -nokeys 2>/dev/null \
        | openssl x509 -noout -ext subjectAltName 2>/dev/null || true
    )"
    if [[ "$current_san" != *"$private_ip"* || "$current_san" != *"$external_host"* ]]; then
      needs_issue=true
    fi
  fi

  if [[ "$needs_issue" == "false" ]]; then
    echo "Keystore up-to-date for $broker_name ($private_ip / $external_host)"
    continue
  fi

  echo "Issuing TLS keystore for $broker_name (SAN: $expected_san)..."
  openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$WORK_DIR/$broker_name.key" 2>/dev/null
  openssl req -new -key "$WORK_DIR/$broker_name.key" -subj "/CN=$broker_name" -out "$WORK_DIR/$broker_name.csr"

  printf '%s\n' \
    "subjectAltName=$expected_san" \
    "keyUsage=critical,digitalSignature,keyEncipherment" \
    "extendedKeyUsage=serverAuth,clientAuth" > "$WORK_DIR/$broker_name.ext"

  openssl x509 -req -in "$WORK_DIR/$broker_name.csr" \
    -CA "$OUT_DIR/ca.crt" -CAkey "$OUT_DIR/ca.key" -CAcreateserial \
    -days 825 -sha256 -extfile "$WORK_DIR/$broker_name.ext" \
    -out "$WORK_DIR/$broker_name.crt" 2>/dev/null

  openssl pkcs12 -export \
    -in "$WORK_DIR/$broker_name.crt" \
    -inkey "$WORK_DIR/$broker_name.key" \
    -certfile "$OUT_DIR/ca.crt" \
    -name "$broker_name" \
    -out "$keystore_path" \
    -passout "file:$OUT_DIR/keystore_password.txt"

  chmod 600 "$keystore_path"
done

echo "All OpenStack broker TLS certificates ready in $OUT_DIR"
