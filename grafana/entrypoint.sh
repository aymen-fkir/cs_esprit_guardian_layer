#!/bin/sh
set -eu

SECRET_FILE=/run/secrets/postgres_grafana_password
if [ ! -f "$SECRET_FILE" ]; then
  echo "ERROR: missing Docker secret $SECRET_FILE" >&2
  exit 1
fi

POSTGRES_GRAFANA_PASSWORD="$(tr -d '\r\n' < "$SECRET_FILE")"
if [ -z "$POSTGRES_GRAFANA_PASSWORD" ]; then
  echo "ERROR: $SECRET_FILE must contain a non-empty password." >&2
  exit 1
fi
export POSTGRES_GRAFANA_PASSWORD

exec /run.sh "$@"
