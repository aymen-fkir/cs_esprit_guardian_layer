#!/usr/bin/env bash
# Creates MOCK RSA-4096 key pairs and stores them in Vault KV v2 for testing.
#
#   public  -> secret/mock-rsa/<name>            (field: public_key_pem)  readable by vault-api
#   private -> secret/mock-rsa-private/<name>    (field: private_key_pem) NOT readable by vault-api
#
# These keys are for tests only. Do not use them to protect real data.
#
# Usage (run on the host, against an unsealed Vault, as an operator):
#   export VAULT_ADDR=https://127.0.0.1:8200 VAULT_CACERT=$PWD/tls/vault-cert.pem
#   export VAULT_TOKEN=<root or admin token>
#   ./scripts/seed-mock-rsa.sh mock-rsa-test [more-names...]
set -euo pipefail

export VAULT_ADDR="${VAULT_ADDR:-https://127.0.0.1:8200}"

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing required command: $1" >&2; exit 1; }; }
need vault
need openssl
need jq

if [[ -z "${VAULT_TOKEN:-}" ]]; then
  echo "Set VAULT_TOKEN to an operator token before running this script." >&2
  exit 1
fi
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <key-name> [key-name...]" >&2
  exit 1
fi

# Key names are used in KV paths, so accept only a strict pattern.
for name in "$@"; do
  if [[ ! "$name" =~ ^[a-z][a-z0-9-]{0,62}$ ]]; then
    echo "Invalid key name: $name (use lowercase letters, digits, hyphens)" >&2
    exit 1
  fi
done

if ! vault secrets list -format=json | jq -e 'has("secret/")' >/dev/null; then
  echo "==> Enabling KV v2 at secret/"
  vault secrets enable -path=secret kv-v2
fi

WORKDIR="$(mktemp -d)"
chmod 700 "$WORKDIR"
cleanup() {
  # Remove private key material from disk even if something fails.
  find "$WORKDIR" -type f -exec sh -c 'command -v shred >/dev/null && shred -u "$1" || rm -f "$1"' _ {} \;
  rm -rf "$WORKDIR"
}
trap cleanup EXIT

for name in "$@"; do
  echo "==> Generating mock RSA-4096 key pair: $name"
  openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:4096 -out "$WORKDIR/$name.key" 2>/dev/null
  openssl pkey -in "$WORKDIR/$name.key" -pubout -out "$WORKDIR/$name.pub"

  vault kv put "secret/mock-rsa/$name" \
    public_key_pem=@"$WORKDIR/$name.pub" \
    purpose="mock test key, not for real data" >/dev/null
  vault kv put "secret/mock-rsa-private/$name" \
    private_key_pem=@"$WORKDIR/$name.key" \
    purpose="mock test key, not for real data" >/dev/null

  echo "    stored public  at secret/mock-rsa/$name"
  echo "    stored private at secret/mock-rsa-private/$name"
done

echo
echo "==> Done. Verify the API can read the public key (after the vault-api container is up):"
echo '    curl -s -H "Authorization: Bearer $(cat secrets/vault-api/token)" http://127.0.0.1:8000/v1/mock/'"$1"'/public'
