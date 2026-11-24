#!/bin/sh
# Creates the MLflow `airflow` service account (#138) through MLflow's auth REST API,
# logged in as `admin`. `airflow` tracks experiments and registers models; it gets no
# admin rights. Safe to rerun: a user that already exists counts as success.
set -eu

read_secret() {
  secret_file="$1"
  if [ ! -f "$secret_file" ]; then
    echo "ERROR: missing Docker secret $secret_file" >&2
    exit 1
  fi

  # tr drops CR too, so a secret file saved on Windows works
  secret_value="$(tr -d '\r\n' < "$secret_file")"
  if [ -z "$secret_value" ]; then
    echo "ERROR: $secret_file must not be empty." >&2
    exit 1
  fi
  printf '%s' "$secret_value"
}

ADMIN_PASSWORD="$(read_secret /run/secrets/mlflow_admin_password)"
AIRFLOW_PASSWORD="$(read_secret /run/secrets/mlflow_airflow_password)"

# Escape backslashes and quotes so the password is valid inside the JSON string
json_password="$(printf '%s' "$AIRFLOW_PASSWORD" | sed 's/\\/\\\\/g; s/"/\\"/g')"

# The body goes through a file so the password never shows up in a process list
umask 077
printf '{"username": "%s", "password": "%s"}' "$AIRFLOW_USER" "$json_password" \
  > /tmp/create_user.json

status="$(curl --silent --show-error --output /tmp/response --write-out '%{http_code}' \
  --user "admin:${ADMIN_PASSWORD}" \
  --header "Content-Type: application/json" \
  --data-binary @/tmp/create_user.json \
  "${MLFLOW_URL}/api/2.0/mlflow/users/create")"
rm -f /tmp/create_user.json

if [ "$status" = "200" ]; then
  echo "Created MLflow user ${AIRFLOW_USER}."
elif grep -q "RESOURCE_ALREADY_EXISTS" /tmp/response; then
  echo "MLflow user ${AIRFLOW_USER} already exists."
else
  echo "ERROR: creating MLflow user ${AIRFLOW_USER} returned HTTP ${status}:" >&2
  cat /tmp/response >&2
  exit 1
fi
