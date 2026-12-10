#!/bin/sh
set -eu

read_secret() {
  SECRET_FILE="/run/secrets/$1"
  if [ ! -f "$SECRET_FILE" ]; then
    echo "ERROR: missing Docker secret $SECRET_FILE" >&2
    exit 1
  fi

  SECRET_VALUE="$(tr -d '\r\n' < "$SECRET_FILE")"
  if [ -z "$SECRET_VALUE" ]; then
    echo "ERROR: $SECRET_FILE must contain a non-empty password." >&2
    exit 1
  fi
  printf '%s' "$SECRET_VALUE"
}

ENV_MODE="$(printf '%s' "${ENVIRONMENT:-prod}" | tr '[:upper:]' '[:lower:]')"

POSTGRES_GRAFANA_PASSWORD="$(read_secret postgres_grafana_password)"
export POSTGRES_GRAFANA_PASSWORD

PROV_SRC=/grafana-provisioning-src
PROV_DST=/var/lib/grafana/provisioning
rm -rf "$PROV_DST"
cp -a "$PROV_SRC" "$PROV_DST"

DS_FILE="$PROV_DST/datasources/datasources.yml"
DEV_DS_SRC="$PROV_DST/datasources.dev.yml"

DASH_SRC=/grafana-dashboards-src
DASH_DST=/var/lib/grafana/dashboards
if [ -d "$DASH_SRC" ]; then
  rm -rf "$DASH_DST"
  cp -a "$DASH_SRC" "$DASH_DST"
fi

if [ "$ENV_MODE" = "dev" ]; then
  ELASTIC_GRAFANA_PASSWORD="$(read_secret elastic_grafana_password)"
  ELASTIC_GRAFANA_URL="${ELASTIC_GRAFANA_URL:-http://elasticsearch:9200}"
  ELASTIC_GRAFANA_USER="${ELASTIC_GRAFANA_USER:-grafana_reader}"
  export ELASTIC_GRAFANA_PASSWORD ELASTIC_GRAFANA_URL ELASTIC_GRAFANA_USER

  mv "$DEV_DS_SRC" "$DS_FILE"

  # Adapt log panels in the runtime dashboard copy from OpenSearch (prod) to
  # local Elasticsearch (dev: guardian-logs index with level.keyword & logger.keyword).
  DASH_JSON="$DASH_DST/guardian-monitoring.json"
  if [ -f "$DASH_JSON" ]; then
    sed \
      -e 's|"type": "grafana-opensearch-datasource"|"type": "elasticsearch"|g' \
      -e 's|"uid": "guardian-opensearch"|"uid": "guardian-elasticsearch"|g' \
      -e 's|"field": "level"|"field": "level.keyword"|g' \
      -e 's|"{{term level}}"|"{{term level.keyword}}"|g' \
      -e 's|"field": "container_name"|"field": "logger.keyword"|g' \
      -e 's|"{{term container_name}}"|"{{term logger.keyword}}"|g' \
      -e 's|OpenSearch logs-\*|Elasticsearch guardian-logs|g' \
      "$DASH_JSON" > "$DASH_JSON.tmp"
    mv "$DASH_JSON.tmp" "$DASH_JSON"
  fi
else
  rm -f "$DEV_DS_SRC"

  OPENSEARCH_GRAFANA_PASSWORD="$(read_secret opensearch_grafana_password)"
  export OPENSEARCH_GRAFANA_PASSWORD

  if [ ! -f /run/secrets/opensearch_ca ]; then
    echo "ERROR: missing Docker secret /run/secrets/opensearch_ca" >&2
    exit 1
  fi

  # Expand the CA into a YAML literal block before Grafana starts. Env expansion
  # cannot inject multiline PEMs without breaking the datasource file.
  TMP_FILE="$DS_FILE.tmp"
  CA_FILE=/run/secrets/opensearch_ca
  awk -v ca_file="$CA_FILE" '
    /__OPENSEARCH_TLS_CA_CERT__/ {
      print "      tlsCACert: |"
      while ((getline line < ca_file) > 0) {
        sub(/\r$/, "", line)
        print "        " line
      }
      close(ca_file)
      next
    }
    { print }
  ' "$DS_FILE" > "$TMP_FILE"
  mv "$TMP_FILE" "$DS_FILE"
fi

exec /run.sh "$@"
