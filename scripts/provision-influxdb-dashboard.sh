#!/bin/sh
# Idempotently provision the Guardian Telemetry dashboard in InfluxDB 2.7
# via an InfluxDB Stack (safe to run on fresh and existing volumes).
set -eu

INFLUXDB_URL="${INFLUXDB_URL:-http://influxdb:8086}"
INFLUXDB_ORG="${INFLUXDB_ORG:-guardian}"
INFLUXDB_BUCKET="${INFLUXDB_BUCKET:-telemetry}"
INFLUXDB_TOKEN_FILE="${INFLUXDB_TOKEN_FILE:-/run/secrets/influxdb_token}"
TEMPLATE_FILE="${INFLUXDB_DASHBOARD_TEMPLATE:-/templates/guardian-telemetry.yml}"
STACK_NAME="${INFLUXDB_DASHBOARD_STACK:-guardian-telemetry-dashboard}"

if [ ! -s "$INFLUXDB_TOKEN_FILE" ]; then
  echo "ERROR: Missing or empty InfluxDB token file: $INFLUXDB_TOKEN_FILE" >&2
  exit 1
fi
if [ ! -f "$TEMPLATE_FILE" ]; then
  echo "ERROR: Missing dashboard template: $TEMPLATE_FILE" >&2
  exit 1
fi

TOKEN="$(tr -d '\r\n' < "$INFLUXDB_TOKEN_FILE")"
RENDERED="/tmp/guardian-telemetry-rendered.yml"
trap 'rm -f "$RENDERED"' EXIT
trap 'rm -f "$RENDERED"; exit 1' HUP INT TERM

# Render the configured bucket name into the template if overridden.
ESCAPED_BUCKET="$(printf '%s' "$INFLUXDB_BUCKET" | sed 's/[\\/&]/\\&/g')"
sed "s|from(bucket: \"telemetry\")|from(bucket: \"${ESCAPED_BUCKET}\")|g" \
  "$TEMPLATE_FILE" > "$RENDERED"

# Look up existing stack ID by name so reruns update in place without duplicates.
STACK_ID="$(
  influx stacks \
    --host "$INFLUXDB_URL" \
    --org "$INFLUXDB_ORG" \
    --token "$TOKEN" \
    --stack-name "$STACK_NAME" \
    --hide-headers 2>/dev/null \
    | awk 'NR == 1 { print $1 }'
)"

if [ -z "$STACK_ID" ]; then
  echo "Initializing InfluxDB stack '${STACK_NAME}' in org '${INFLUXDB_ORG}'..."
  STACK_ID="$(
    influx stacks init \
      --host "$INFLUXDB_URL" \
      --org "$INFLUXDB_ORG" \
      --token "$TOKEN" \
      --stack-name "$STACK_NAME" \
      --stack-description "Guardian Layer default telemetry dashboard" \
      --hide-headers \
      | awk 'NR == 1 { print $1 }'
  )"
fi

echo "Applying dashboard template '${TEMPLATE_FILE}' to stack '${STACK_ID}' (bucket=${INFLUXDB_BUCKET})..."
influx apply \
  --host "$INFLUXDB_URL" \
  --org "$INFLUXDB_ORG" \
  --token "$TOKEN" \
  --stack-id "$STACK_ID" \
  --force yes \
  --file "$RENDERED"

echo "Guardian Telemetry dashboard provisioned in InfluxDB (${INFLUXDB_URL})."
