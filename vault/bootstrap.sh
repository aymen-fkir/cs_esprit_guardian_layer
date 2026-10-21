#!/usr/bin/env bash
# Bootstrap single-owner : 1 clé d'unseal, 1 policy, 1 AppRole.
set -euo pipefail

export VAULT_ADDR="${VAULT_ADDR:-https://127.0.0.1:8200}"
export VAULT_SKIP_VERIFY="${VAULT_SKIP_VERIFY:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_DIR="$SCRIPT_DIR/policies"
INIT_OUTPUT="$SCRIPT_DIR/init-output.json"

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing: $1" >&2; exit 1; }; }
need vault; need jq

STATUS_JSON="$(vault status -format=json 2>/dev/null || true)"
[[ -n "$STATUS_JSON" ]] || { echo "Vault injoignable (docker compose ps)" >&2; exit 1; }
INITIALIZED="$(echo "$STATUS_JSON" | jq -r '.initialized')"
SEALED="$(echo "$STATUS_JSON" | jq -r '.sealed')"

if [[ "$INITIALIZED" != "true" ]]; then
  echo "==> Init : 1 part de clé, seuil 1"
  vault operator init -key-shares=1 -key-threshold=1 -format=json > "$INIT_OUTPUT"
  chmod 600 "$INIT_OUTPUT"
  echo "    Clé d'unseal + token root écrits dans $INIT_OUTPUT"
  echo "    >>> Sauvegarde la clé hors ligne, puis SUPPRIME ce fichier."
  echo "    >>> Ensuite : vault operator unseal, puis relance ./bootstrap.sh avec VAULT_TOKEN."
  exit 0
fi

[[ "$SEALED" != "true" ]] || { echo "Vault est scellé : vault operator unseal" >&2; exit 1; }
[[ -n "${VAULT_TOKEN:-}" ]] || { echo "export VAULT_TOKEN=<token root> d'abord" >&2; exit 1; }

echo "==> Transit + clé unique 'guardian' (rsa-4096, non exportable)"
vault secrets enable -path=transit transit 2>/dev/null || echo "    (déjà activé)"
if vault read transit/keys/guardian >/dev/null 2>&1; then
  echo "    guardian : existe déjà"
else
  vault write -f transit/keys/guardian type=rsa-4096 exportable=false
fi

echo "==> KV v2"
vault secrets enable -path=secret -version=2 kv 2>/dev/null || echo "    (déjà activé)"

echo "==> Policy + AppRole uniques : vault-owner"
vault policy write vault-owner "$POLICY_DIR/vault-owner-policy.hcl"
vault auth enable approle 2>/dev/null || echo "    (approle déjà activé)"
vault write auth/approle/role/vault-owner \
  token_policies="vault-owner" \
  token_ttl=15m token_max_ttl=1h \
  secret_id_ttl=0 \
  token_bound_cidrs="127.0.0.1/32,172.16.0.0/12"

OWNER_SECRETS="$SCRIPT_DIR/secrets/vault-owner"
if [[ ! -f "$OWNER_SECRETS/secret-id" ]]; then
  mkdir -p "$OWNER_SECRETS"; chmod 700 "$SCRIPT_DIR/secrets" "$OWNER_SECRETS"
  vault read -field=role_id auth/approle/role/vault-owner/role-id > "$OWNER_SECRETS/role-id"
  vault write -f -field=secret_id auth/approle/role/vault-owner/secret-id > "$OWNER_SECRETS/secret-id"
  chmod 600 "$OWNER_SECRETS"/*
fi

echo "==> Audit"
vault audit enable file file_path=/vault/data/audit.log 2>/dev/null || echo "    (déjà activé)"

echo
echo "==> Terminé. Dernière étape : révoquer le token root :  vault token revoke -self"
