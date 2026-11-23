#!/bin/sh
# Starts the MLflow tracking server and model registry (#138).
#
# Docker secrets are files, but MLflow wants its passwords inside URIs and env vars,
# so this script reads the secrets, builds:
#   - the backend store URI (runs, models, tags) for the MLFLOW_DB_NAME database,
#   - the basic-auth config file whose database_uri points at MLFLOW_AUTH_DB_NAME,
#   - the S3 credentials boto3 reads for the artifact bucket,
# and then replaces itself with `mlflow server`. Nothing here prints a secret.
# Switching from the local stand-ins to Supabase changes only the MLFLOW_DB_*,
# MLFLOW_S3_ENDPOINT_URL values and the secret files, not this script.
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

# Percent-encode a value for a URI, so passwords with @ : / # work
url_encode() {
  python -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$1"
}

# MLflow reads the auth config with configparser, where % starts an interpolation;
# doubling it keeps percent-encoded passwords (and a % in the admin password) literal
ini_escape() {
  printf '%s' "$1" | sed 's/%/%%/g'
}

DB_PASSWORD="$(url_encode "$(read_secret /run/secrets/mlflow_db_password)")"
ADMIN_PASSWORD="$(read_secret /run/secrets/mlflow_admin_password)"
AWS_ACCESS_KEY_ID="$(read_secret /run/secrets/s3_access_key)"
AWS_SECRET_ACCESS_KEY="$(read_secret /run/secrets/s3_secret_key)"
export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
# The basic-auth app signs its CSRF tokens with this key and refuses to start without it
MLFLOW_FLASK_SERVER_SECRET_KEY="$(read_secret /run/secrets/mlflow_flask_secret_key)"
export MLFLOW_FLASK_SERVER_SECRET_KEY
# boto3 reads the endpoint from MLFLOW_S3_ENDPOINT_URL, set in compose

# psycopg2 is the driver installed in mlflow/requirements.txt; plain postgresql://
# would make this SQLAlchemy pick psycopg (v3), which the image lacks
DB_SERVER="${MLFLOW_DB_USER}:${DB_PASSWORD}@${MLFLOW_DB_HOST}:${MLFLOW_DB_PORT}"
BACKEND_STORE_URI="postgresql+psycopg2://${DB_SERVER}/${MLFLOW_DB_NAME}"
AUTH_DB_URI="postgresql+psycopg2://${DB_SERVER}/${MLFLOW_AUTH_DB_NAME}"

# The auth config holds passwords, so only this user can read it. admin_password is
# used only on the first start, to create the admin; MLflow ignores it afterwards.
umask 077
MLFLOW_AUTH_CONFIG_PATH=/tmp/basic_auth.ini
cat > "$MLFLOW_AUTH_CONFIG_PATH" <<INI
[mlflow]
default_permission = READ
database_uri = $(ini_escape "$AUTH_DB_URI")
admin_username = admin
admin_password = $(ini_escape "$ADMIN_PASSWORD")
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
grant_default_workspace_access = false
INI
export MLFLOW_AUTH_CONFIG_PATH

exec mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --app-name basic-auth \
  --backend-store-uri "$BACKEND_STORE_URI" \
  --artifacts-destination "s3://${MLFLOW_ARTIFACT_BUCKET}" \
  --serve-artifacts \
  --allowed-hosts "$MLFLOW_ALLOWED_HOSTS"
