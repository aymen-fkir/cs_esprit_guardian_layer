#!/bin/sh
set -eu

CHANNEL="${1:-unknown}"
SECRET_FILE="${2:-}"

RAW_URLS="${ROTATION_WEBHOOK_URL:-${GUARDIAN_ROTATION_URL:-}}"
if [ -z "$RAW_URLS" ]; then
  exit 0
fi

TIMEOUT_S="${ROTATION_WEBHOOK_TIMEOUT:-2}"
case "$TIMEOUT_S" in
  ''|*[!0-9]*) TIMEOUT_S=2 ;;
  0) TIMEOUT_S=1 ;;
esac

SAFE_CHANNEL="$(printf '%s' "$CHANNEL" | tr -cd 'A-Za-z0-9._:/-')"
[ -n "$SAFE_CHANNEL" ] || SAFE_CHANNEL="unknown"

KID=""
if [ -n "$SECRET_FILE" ] && [ -f "$SECRET_FILE" ]; then
  KID="$(
    sed -n 's/.*"kid"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$SECRET_FILE" \
      | head -n 1 \
      | tr -cd 'A-Za-z0-9._:-'
  )"
fi

TIMESTAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo '')"
PAYLOAD="{\"rotation\":true,\"event\":\"key_rotated\",\"channel\":\"${SAFE_CHANNEL}\",\"kid\":\"${KID}\",\"timestamp\":\"${TIMESTAMP}\"}"

HAS_WGET=0
HAS_CURL=0
if command -v wget >/dev/null 2>&1; then
  HAS_WGET=1
elif command -v curl >/dev/null 2>&1; then
  HAS_CURL=1
else
  exit 0
fi

fire_post() {
  target_url="$1"
  # Detach completely and close stdio pipe FDs so Vault Agent's exec never blocks
  # waiting for an HTTP response or lingering background descriptors.
  if [ "$HAS_WGET" -eq 1 ]; then
    (
      wget -q -O /dev/null -T "$TIMEOUT_S" \
        --header="Content-Type: application/json" \
        --post-data="$PAYLOAD" \
        "$target_url" 2>/dev/null || true
    ) </dev/null >/dev/null 2>&1 &
  else
    (
      curl -sS -o /dev/null -m "$TIMEOUT_S" \
        -X POST \
        -H "Content-Type: application/json" \
        -d "$PAYLOAD" \
        "$target_url" 2>/dev/null || true
    ) </dev/null >/dev/null 2>&1 &
  fi
}

OLD_IFS="$IFS"
IFS=','
for raw_url in $RAW_URLS; do
  IFS="$OLD_IFS"
  clean_url="$(printf '%s' "$raw_url" | tr -d ' \t\r\n')"
  case "$clean_url" in
    http://*|https://*)
      fire_post "$clean_url"
      ;;
  esac
  IFS=','
done
IFS="$OLD_IFS"

exit 0
