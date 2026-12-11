#!/bin/sh
set -eu

SECRETS_DIR="${VAULT_SECRETS_DIR:-/vault/secrets}"
AUTH_SOURCE_DIR="/vault/auth"
AUTH_RUNTIME_DIR="/tmp/vault-auth"
READY_MARKER="/tmp/vault-agent.ready"
FLINK_GID="${FLINK_GID:-9999}"

VAULT_UID="$(id -u vault 2>/dev/null || echo 100)"
VAULT_GID="$(id -g vault 2>/dev/null || echo 1000)"

# Prepare shared volume directories with setgid `flink` group (9999) so Flink
# JobManager/TaskManagers (mounted :ro) can read 0640/0644 keys rendered by Vault Agent.
mkdir -p \
  "${SECRETS_DIR}/comm/twin/guardian" \
  "${SECRETS_DIR}/comm/brain/guardian" \
  "${SECRETS_DIR}/comm/guardian/twin" \
  "${SECRETS_DIR}/comm/guardian/brain" \
  "${SECRETS_DIR}/comm/guardian/guardian" \
  "${SECRETS_DIR}/signing/guardian" \
  "${SECRETS_DIR}/mcp/guardian" \
  "${SECRETS_DIR}/broker/kafka"
chown -R "${VAULT_UID}:${FLINK_GID}" "${SECRETS_DIR}"
find "${SECRETS_DIR}" -type d -exec chmod 2750 {} +

read_first_file() {
  for candidate in "$@"; do
    if [ -f "$candidate" ] && [ -s "$candidate" ]; then
      tr -d '\r\n' < "$candidate"
      return 0
    fi
  done
  return 1
}

ENV_MODE="$(printf '%s' "${ENVIRONMENT:-dev}" | tr '[:upper:]' '[:lower:]')"

if [ "$ENV_MODE" != "prod" ]; then
  echo "INFO: Vault Agent disabled in ENVIRONMENT=${ENV_MODE} (activated only when ENVIRONMENT=prod; services fall back to .env and ./secrets/)." >&2
  : > "$READY_MARKER"
  trap 'rm -f "$READY_MARKER"; exit 0' TERM INT
  while :; do
    sleep 3600 &
    wait $!
  done
fi

ROLE_ID="${VAULT_ROLE_ID:-}"
if [ -z "$ROLE_ID" ]; then
  ROLE_ID="$(read_first_file \
    "${AUTH_SOURCE_DIR}/role_id" \
    "${AUTH_SOURCE_DIR}/role_id.txt" \
    "/run/secrets/vault_role_id" || true)"
fi

SECRET_ID="${VAULT_SECRET_ID:-}"
if [ -z "$SECRET_ID" ]; then
  SECRET_ID="$(read_first_file \
    "${AUTH_SOURCE_DIR}/secret_id" \
    "${AUTH_SOURCE_DIR}/secret_id.txt" \
    "/run/secrets/vault_secret_id" || true)"
fi

if [ -z "${VAULT_ADDR:-}" ] || [ -z "$ROLE_ID" ] || [ -z "$SECRET_ID" ]; then
  echo "ERROR: VAULT_ADDR, role_id, and secret_id are required when ENVIRONMENT=${ENV_MODE}." >&2
  exit 1
fi

rm -f "$READY_MARKER"

mkdir -p "$AUTH_RUNTIME_DIR"
umask 077
printf '%s' "$ROLE_ID" > "${AUTH_RUNTIME_DIR}/role_id"
printf '%s' "$SECRET_ID" > "${AUTH_RUNTIME_DIR}/secret_id"
unset ROLE_ID SECRET_ID VAULT_ROLE_ID VAULT_SECRET_ID

chown -R "${VAULT_UID}:${VAULT_GID}" "$AUTH_RUNTIME_DIR"
chmod 0700 "$AUTH_RUNTIME_DIR"
chmod 0600 "${AUTH_RUNTIME_DIR}/role_id" "${AUTH_RUNTIME_DIR}/secret_id"

if [ -z "${VAULT_NAMESPACE:-}" ]; then
  unset VAULT_NAMESPACE
fi
if [ -z "${VAULT_CACERT:-}" ]; then
  unset VAULT_CACERT
fi

# Ensure directories created dynamically by Vault Agent preserve group read/exec (0750).
umask 0027

if command -v su-exec >/dev/null 2>&1; then
  exec su-exec "${VAULT_UID}:${VAULT_GID}" vault agent -config=/vault/config/agent.hcl
fi

exec vault agent -config=/vault/config/agent.hcl
