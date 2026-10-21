#!/usr/bin/env bash
# Prouve : TLS imposé, chaque service s'authentifie avec son seul AppRole,
# écrit dans son chemin, et est refusé sur celui des autres.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export VAULT_ADDR="${VAULT_ADDR:-https://127.0.0.1:8200}"
export VAULT_CACERT="$PWD/tls/ca.pem"
unset VAULT_TOKEN
SERVICES=(guardian-layer)

if curl -sf --max-time 3 http://127.0.0.1:8200/v1/sys/health >/dev/null 2>&1; then
  echo "FAIL  HTTP clair accepté"; else echo "PASS  HTTP clair refusé (TLS imposé)"; fi

declare -A TOKEN
for s in "${SERVICES[@]}"; do
  TOKEN[$s]="$(vault write -field=token auth/approle/login \
    role_id="$(cat secrets/$s/role-id)" secret_id="$(cat secrets/$s/secret-id)")" \
    && echo "PASS  $s : login AppRole" || echo "FAIL  $s : login"
  VAULT_TOKEN="${TOKEN[$s]}" vault kv put "secret/$s/test" value=ok >/dev/null \
    && echo "PASS  $s : écriture dans secret/$s/" || echo "FAIL  $s : écriture"
done

# Contre-test d'isolation : un chemin qui n'appartient pas au service doit être refusé.
for s in "${SERVICES[@]}"; do
  out="$(VAULT_TOKEN="${TOKEN[$s]}" vault kv get "secret/autre-service/test" 2>&1)"
  grep -q "permission denied" <<<"$out" \
    && echo "PASS  $s refusé sur secret/autre-service/" || echo "FAIL  $s a accès à un chemin étranger"
done
