#!/usr/bin/env bash
# Creates the guardian-app policy and AppRole, and writes its credentials to
# secrets/guardian-app/ (mode 600). Run once; re-run after deleting that folder
# to rotate the secret-id.
#
#   export VAULT_ADDR=https://127.0.0.1:8200 VAULT_CACERT=$PWD/tls/vault-cert.pem
#   export VAULT_TOKEN=<admin token>
#   ./scripts/create-guardian-app-role.sh
set -euo pipefail

: "${VAULT_ADDR:?set VAULT_ADDR}"
: "${VAULT_TOKEN:?set VAULT_TOKEN to an admin token}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
OUT_DIR="$PROJECT_DIR/secrets/guardian-app"

vault policy write guardian-app "$PROJECT_DIR/policies/guardian-app-policy.hcl"

vault write auth/approle/role/guardian-app \
  token_policies="guardian-app" \
  token_ttl=15m \
  token_max_ttl=1h \
  secret_id_ttl=24h

if [[ -f "$OUT_DIR/secret-id" ]]; then
  echo "guardian-app credentials already exist in $OUT_DIR; delete the folder to rotate."
  exit 0
fi

mkdir -p "$OUT_DIR"
chmod 700 "$PROJECT_DIR/secrets" "$OUT_DIR" 2>/dev/null || chmod 700 "$OUT_DIR"
vault read -field=role_id auth/approle/role/guardian-app/role-id > "$OUT_DIR/role-id"
vault write -f -field=secret_id auth/approle/role/guardian-app/secret-id > "$OUT_DIR/secret-id"
chmod 600 "$OUT_DIR/role-id" "$OUT_DIR/secret-id"

echo "Wrote role-id and secret-id to $OUT_DIR (mode 600)."
echo "Next: store the secret with: vault kv put secret/guardian/postgres POSTGRES_PASSWORD=\"\$(openssl rand -hex 32)\""
