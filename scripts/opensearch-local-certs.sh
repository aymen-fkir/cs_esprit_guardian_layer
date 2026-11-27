#!/usr/bin/env bash
# Dev only: a throwaway CA and node certificate for docker-compose.opensearch-local.yml.
# Does nothing when the files already exist. Run from anywhere: bash scripts/opensearch-local-certs.sh
# Step 1 of the local run; the rest (passwords, Fluent Bit conf, setup jobs) is in the
# header of docker-compose.opensearch-local.yml.
set -euo pipefail

# Git Bash would rewrite "/CN=..." into a Windows path. With conversion off, every
# path handed to openssl must be relative, so the work happens inside secrets/.
export MSYS_NO_PATHCONV=1

dir="$(cd "$(dirname "$0")/.." && pwd)/secrets"
ca="$dir/opensearch_ca.pem"
cert="$dir/opensearch-local.pem"
key="$dir/opensearch-local-key.pem"

if [[ -e "$ca" || -e "$cert" || -e "$key" ]]; then
    if [[ -e "$ca" && -e "$cert" && -e "$key" ]]; then
        echo "local opensearch certificates already exist, nothing to do"
        exit 0
    fi
    echo "some of $ca, $cert, $key exist but not all; remove them by hand first" >&2
    exit 1
fi

mkdir -p "$dir"
cd "$dir"
work=".certs-tmp.$$"
mkdir "$work"
trap 'rm -rf "$work"' EXIT

openssl req -x509 -newkey rsa:2048 -nodes -days 825 -sha256 \
    -subj "/CN=guardian-opensearch-local-ca" \
    -keyout "$work/ca-key.pem" -out "$work/ca.pem"

# OpenSearch wants a PKCS#8 key; genpkey writes one.
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$work/node-key.pem"
openssl req -new -key "$work/node-key.pem" -subj "/CN=opensearch-local" -out "$work/node.csr"
# localhost lets the host-side setup jobs reach the published port.
printf '%s\n' \
    "subjectAltName=DNS:opensearch-local,DNS:localhost" \
    "keyUsage=critical,digitalSignature,keyEncipherment" \
    "extendedKeyUsage=serverAuth,clientAuth" > "$work/node.ext"
openssl x509 -req -in "$work/node.csr" -CA "$work/ca.pem" -CAkey "$work/ca-key.pem" \
    -CAcreateserial -days 825 -sha256 -extfile "$work/node.ext" -out "$work/node.pem"

# The CA key is dropped with $work: nothing else can be signed later.
mv "$work/ca.pem" "$ca"
mv "$work/node.pem" "$cert"
mv "$work/node-key.pem" "$key"
# The container's opensearch user (uid 1000) must read the key through the bind mount.
chmod 644 "$ca" "$cert" "$key"
echo "wrote $ca, $cert, $key"
