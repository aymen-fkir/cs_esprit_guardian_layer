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

POSTGRES_GRAFANA_PASSWORD="$(read_secret postgres_grafana_password)"
OPENSEARCH_GRAFANA_PASSWORD="$(read_secret opensearch_grafana_password)"
export POSTGRES_GRAFANA_PASSWORD OPENSEARCH_GRAFANA_PASSWORD

if [ ! -f /run/secrets/opensearch_ca ]; then
  echo "ERROR: missing Docker secret /run/secrets/opensearch_ca" >&2
  exit 1
fi

PROV_SRC=/grafana-provisioning-src
PROV_DST=/var/lib/grafana/provisioning
rm -rf "$PROV_DST"
cp -a "$PROV_SRC" "$PROV_DST"

# Expand the CA into a YAML literal block before Grafana starts. Env expansion
# cannot inject multiline PEMs without breaking the datasource file.
DS_FILE="$PROV_DST/datasources/datasources.yml"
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

exec /run.sh "$@"
