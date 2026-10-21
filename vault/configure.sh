#!/usr/bin/env bash
# Un AppRole + une policy + une clé Transit + un chemin KV PAR service.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export VAULT_ADDR="${VAULT_ADDR:-https://127.0.0.1:8200}"
export VAULT_CACERT="$PWD/tls/ca.pem"
SERVICES=(guardian-layer)
[[ -n "${VAULT_TOKEN:-}" ]] || { echo "export VAULT_TOKEN=<token root> d'abord" >&2; exit 1; }

vault secrets enable -path=transit transit 2>/dev/null || echo "(transit déjà activé)"
vault secrets enable -path=secret -version=2 kv 2>/dev/null || echo "(kv déjà activé)"
vault auth enable approle 2>/dev/null || echo "(approle déjà activé)"
vault audit enable file file_path=/vault/data/audit.log 2>/dev/null || echo "(audit déjà activé)"

for svc in "${SERVICES[@]}"; do
  echo "==> $svc"
  vault read "transit/keys/$svc" >/dev/null 2>&1 || vault write -f "transit/keys/$svc" type=rsa-4096 exportable=false >/dev/null

  vault policy write "$svc" - >/dev/null <<POLICY
path "secret/data/$svc/*"     { capabilities = ["create", "read", "update", "delete"] }
path "secret/metadata/$svc/*" { capabilities = ["read", "list"] }
path "transit/encrypt/$svc"   { capabilities = ["update"] }
path "transit/decrypt/$svc"   { capabilities = ["update"] }
path "transit/sign/$svc"      { capabilities = ["update"] }
path "transit/verify/$svc"    { capabilities = ["update"] }
POLICY

  vault write "auth/approle/role/$svc" \
    token_policies="$svc" token_ttl=15m token_max_ttl=1h \
    secret_id_ttl=0 token_bound_cidrs="127.0.0.1/32,172.16.0.0/12" >/dev/null

  d="secrets/$svc"
  if [[ ! -f "$d/secret-id" ]]; then
    mkdir -p "$d"; chmod 700 secrets "$d"
    vault read -field=role_id "auth/approle/role/$svc/role-id" > "$d/role-id"
    vault write -f -field=secret_id "auth/approle/role/$svc/secret-id" > "$d/secret-id"
    chmod 600 "$d"/*
  fi
done
echo "==> Terminé. Révoque le token root : vault token revoke -self"
