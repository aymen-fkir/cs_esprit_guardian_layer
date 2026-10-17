#!/usr/bin/env bash
# One-time (and safely re-runnable) bootstrap for the Vault container:
#   1. initializes Vault if not already initialized
#   2. enables the Transit engine and creates the 3 department key pairs
#   3. enables AppRole auth
#   4. loads the policies and binds the department + vault-api AppRoles
#   5. enables file + syslog audit devices
#
# Run this from the HOST, against the already-unsealed Vault, NOT from
# inside the container's entrypoint — it must never race the seal state.
#
#   ./bootstrap.sh
#
set -euo pipefail

export VAULT_ADDR="${VAULT_ADDR:-https://127.0.0.1:8200}"
# Self-signed cert for a lab/class setup — drop this once using a trusted CA cert.
export VAULT_SKIP_VERIFY="${VAULT_SKIP_VERIFY:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_DIR="$SCRIPT_DIR/policies"
INIT_OUTPUT="$SCRIPT_DIR/init-output.json"

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing required command: $1" >&2; exit 1; }; }
need vault
need jq

echo "==> Checking Vault status at $VAULT_ADDR"
STATUS_JSON="$(vault status -format=json 2>/dev/null || true)"

if [[ -z "$STATUS_JSON" ]]; then
  echo "Could not reach Vault at $VAULT_ADDR. Is the container up? (docker compose ps)" >&2
  exit 1
fi

INITIALIZED="$(echo "$STATUS_JSON" | jq -r '.initialized')"
SEALED="$(echo "$STATUS_JSON" | jq -r '.sealed')"

if [[ "$INITIALIZED" != "true" ]]; then
  echo "==> Vault is not initialized. Initializing with a 5-share, 2-threshold quorum..."
  vault operator init -key-shares=5 -key-threshold=2 -format=json > "$INIT_OUTPUT"
  chmod 600 "$INIT_OUTPUT"
  echo "    Wrote unseal keys + initial root token to: $INIT_OUTPUT"
  echo "    >>> Distribute the 5 unseal key shares to 5 separate people NOW."
  echo "    >>> Move the root token to your offline Admin credential, then delete this file."
  echo
  echo "==> Unseal with any 2 of the 5 keys before continuing:"
  echo "    vault operator unseal   (share 1, from one person's machine)"
  echo "    vault operator unseal   (share 2, from a different person's machine)"
  exit 0
fi

if [[ "$SEALED" == "true" ]]; then
  echo "Vault is initialized but SEALED. Run 'vault operator unseal' twice (2 different people/shares) before re-running this script." >&2
  exit 1
fi

echo "==> Vault is initialized and unsealed. Continuing bootstrap."

if [[ -z "${VAULT_TOKEN:-}" ]]; then
  echo "Set VAULT_TOKEN to an Admin (or the initial root) token before running this script:" >&2
  echo "    export VAULT_TOKEN=..." >&2
  exit 1
fi

echo "==> Enabling the Transit secrets engine"
vault secrets enable -path=transit transit 2>/dev/null || echo "    (already enabled)"

echo "==> Creating the 3 department Transit key pairs (private key never leaves Vault)"
for dept in dept-a dept-b dept-c; do
  if vault read -format=json "transit/keys/${dept}" >/dev/null 2>&1; then
    echo "    ${dept}: key already exists, skipping"
  else
    vault write -f "transit/keys/${dept}" type=rsa-4096 exportable=false
    echo "    ${dept}: created (rsa-4096, exportable=false)"
  fi
done

echo "==> Enabling AppRole auth"
vault auth enable approle 2>/dev/null || echo "    (already enabled)"

echo "==> Writing policies and binding department AppRoles"
for dept in dept-a dept-b dept-c; do
  vault policy write "${dept}" "$POLICY_DIR/${dept}-policy.hcl"
  vault write "auth/approle/role/${dept}" \
    token_policies="${dept}" \
    token_ttl=15m \
    token_max_ttl=1h \
    secret_id_ttl=24h
  echo "    ${dept}: policy + AppRole bound"
done

vault policy write admin "$POLICY_DIR/admin-policy.hcl"
echo "    admin: policy written (bind it to your real auth method — OIDC/LDAP — separately)"

echo "==> Creating the vault-api AppRole (read-only public keys + decrypt on dept keys)"
vault policy write vault-api "$POLICY_DIR/vault-api-policy.hcl"
vault write auth/approle/role/vault-api \
  token_policies="vault-api" \
  token_ttl=15m \
  token_max_ttl=1h \
  secret_id_ttl=24h
echo "    vault-api: policy + AppRole bound"

# Credentials for the vault-api container, mounted from ./secrets/vault-api.
# Created once; delete the directory and re-run to rotate them.
API_SECRETS="$SCRIPT_DIR/secrets/vault-api"
if [[ ! -f "$API_SECRETS/secret-id" ]]; then
  mkdir -p "$API_SECRETS"
  chmod 700 "$SCRIPT_DIR/secrets" "$API_SECRETS"
  vault read -field=role_id auth/approle/role/vault-api/role-id > "$API_SECRETS/role-id"
  vault write -f -field=secret_id auth/approle/role/vault-api/secret-id > "$API_SECRETS/secret-id"
  openssl rand -hex 32 > "$API_SECRETS/token"
  chmod 600 "$API_SECRETS"/role-id "$API_SECRETS"/secret-id "$API_SECRETS"/token
  echo "    wrote role-id, secret-id and API token to $API_SECRETS (mode 600)"
  echo "    >>> The container runs as UID 10001. Run: sudo chown 10001:10001 $API_SECRETS/*"
else
  echo "    vault-api credentials already exist in $API_SECRETS, skipping"
fi

echo "==> Enabling audit logging"
vault audit enable file file_path=/vault/data/audit.log 2>/dev/null || echo "    (file audit device already enabled)"

echo
echo "==> Bootstrap complete."
echo "    Verify with: vault policy list"
echo "                 vault read transit/keys/dept-a"
