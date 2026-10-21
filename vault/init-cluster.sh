#!/usr/bin/env bash
# Initialise vault-1 (1 part de clé, seuil 1) puis déverrouille les 3 nœuds.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export VAULT_CACERT="$PWD/tls/ca.pem"
NODES=("https://127.0.0.1:8200" "https://127.0.0.1:8202" "https://127.0.0.1:8203")
command -v vault >/dev/null && command -v jq >/dev/null || { echo "vault et jq requis" >&2; exit 1; }

field() { VAULT_ADDR="$1" vault status -format=json 2>/dev/null | jq -r ".$2" || true; }

if [[ "$(field "${NODES[0]}" initialized)" != "true" ]]; then
  echo "==> Init sur vault-1"
  VAULT_ADDR="${NODES[0]}" vault operator init -key-shares=1 -key-threshold=1 -format=json > init-output.json
  chmod 600 init-output.json
fi
[[ -f init-output.json ]] || { echo "init-output.json absent : la clé d'unseal est nécessaire" >&2; exit 1; }
KEY="$(jq -r '.unseal_keys_b64[0]' init-output.json)"

for addr in "${NODES[@]}"; do
  for _ in $(seq 1 30); do
    [[ "$(field "$addr" initialized)" == "true" ]] && break
    sleep 2
  done
  [[ "$(field "$addr" sealed)" == "false" ]] || VAULT_ADDR="$addr" vault operator unseal "$KEY" >/dev/null
  echo "==> $addr : déverrouillé"
done

echo
echo ">>> COPIE la clé d'unseal hors de la VM : jq -r '.unseal_keys_b64[0]' init-output.json"
echo ">>> Ne supprime init-output.json qu'après."
