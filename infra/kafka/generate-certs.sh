#!/usr/bin/env bash
# Generate CA and per-broker PKCS12 keystores for Kafka SASL_SSL.
# Idempotent: does nothing if all expected files already exist.
# Run from anywhere: bash infra/kafka/generate-certs.sh
set -euo pipefail

# Git Bash would rewrite "/CN=..." into a Windows path. With conversion off,
# every path handed to openssl must be relative, so work happens inside secrets/kafka.
export MSYS_NO_PATHCONV=1

root_dir="$(cd "$(dirname "$0")/../.." && pwd)"
out_dir="$root_dir/secrets/kafka"

expected_files=(
  "$out_dir/ca.crt"
  "$out_dir/keystore_password.txt"
  "$out_dir/kafka-1.keystore.p12"
  "$out_dir/kafka-2.keystore.p12"
  "$out_dir/kafka-3.keystore.p12"
)

all_exist=true
any_exist=false
for f in "${expected_files[@]}"; do
  if [[ -e "$f" ]]; then
    any_exist=true
  else
    all_exist=false
  fi
done

if [[ "$all_exist" = true ]]; then
  echo "Kafka SSL certificates already exist in $out_dir, nothing to do"
  exit 0
fi

if [[ "$any_exist" = true ]]; then
  echo "ERROR: Partial Kafka SSL files found in $out_dir; remove them manually first" >&2
  exit 1
fi

mkdir -p "$out_dir"
cd "$out_dir"
work=".certs-tmp.$$"
mkdir "$work"
trap 'rm -rf "$work"' EXIT

# Generate a hex password for the PKCS12 keystores (no trailing newline).
openssl rand -hex 24 | tr -d '\r\n' > "$work/keystore_password.txt"

# Generate CA key and self-signed certificate.
openssl req -x509 -newkey rsa:2048 -nodes -days 825 -sha256 \
  -subj "/CN=guardian-kafka-ca" \
  -keyout "$work/ca.key" -out "$work/ca.crt"

for broker in kafka-1 kafka-2 kafka-3; do
  openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$work/$broker.key"
  openssl req -new -key "$work/$broker.key" -subj "/CN=$broker" -out "$work/$broker.csr"

  printf '%s\n' \
    "subjectAltName=DNS:$broker,DNS:localhost,IP:127.0.0.1" \
    "keyUsage=critical,digitalSignature,keyEncipherment" \
    "extendedKeyUsage=serverAuth,clientAuth" > "$work/$broker.ext"

  openssl x509 -req -in "$work/$broker.csr" \
    -CA "$work/ca.crt" -CAkey "$work/ca.key" -CAcreateserial \
    -days 825 -sha256 -extfile "$work/$broker.ext" \
    -out "$work/$broker.crt"

  openssl pkcs12 -export \
    -in "$work/$broker.crt" \
    -inkey "$work/$broker.key" \
    -certfile "$work/ca.crt" \
    -name "$broker" \
    -out "$work/$broker.keystore.p12" \
    -passout "file:$work/keystore_password.txt"
done

mv "$work/ca.crt" "$out_dir/ca.crt"
mv "$work/keystore_password.txt" "$out_dir/keystore_password.txt"
for broker in kafka-1 kafka-2 kafka-3; do
  mv "$work/$broker.keystore.p12" "$out_dir/$broker.keystore.p12"
done

# Kafka container runs as uid 1000 (appuser) and must read mounted certs/keystores/credentials.
chmod 644 "$out_dir/ca.crt" "$out_dir"/kafka-*.keystore.p12 "$out_dir/keystore_password.txt"

echo "Generated Kafka SSL certificates in $out_dir"
