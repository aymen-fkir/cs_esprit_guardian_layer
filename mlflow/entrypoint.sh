#!/bin/sh
# Starts the MLflow tracking server and model registry (#138).
#
# Docker secrets are files, but MLflow wants its passwords inside URIs and env vars,
# so this script reads the secrets, builds:
#   - one Supabase database URI, used for runs/models and for the basic-auth users,
#   - the basic-auth config file,
#   - the S3 credentials boto3 reads for the Supabase artifact bucket,
# and then replaces itself with `mlflow server`. Nothing here prints a secret.
set -eu

# The Supabase settings come from .env; stop with a clear message if one is missing
: "${MLFLOW_DB_HOST:?set MLFLOW_DB_HOST in .env (the Supabase pooler host)}"
: "${MLFLOW_DB_USER:?set MLFLOW_DB_USER in .env (mlflow_user.<project-ref>)}"
: "${MLFLOW_S3_ENDPOINT_URL:?set MLFLOW_S3_ENDPOINT_URL in .env (the Supabase S3 endpoint)}"
: "${AWS_DEFAULT_REGION:?set MLFLOW_S3_REGION in .env (the Supabase project region)}"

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
# Fernet key used to encrypt webhook secrets in Postgres; without it MLflow generates
# an ephemeral key on each start and cannot decrypt existing webhooks after a restart
MLFLOW_WEBHOOK_SECRET_ENCRYPTION_KEY="$(read_secret /run/secrets/mlflow_webhook_encryption_key)"
export MLFLOW_WEBHOOK_SECRET_ENCRYPTION_KEY
# boto3 reads the endpoint from MLFLOW_S3_ENDPOINT_URL, set in compose

# psycopg2 is the driver installed in mlflow/requirements.txt; plain postgresql://
# would make this SQLAlchemy pick psycopg (v3), which the image lacks
# Tracking and auth share this URI: mlflow_user's search_path puts both sets of tables
# in schema `mlflow`, and their names don't clash (auth has its own alembic table)
DB_URI="postgresql+psycopg2://${MLFLOW_DB_USER}:${DB_PASSWORD}@${MLFLOW_DB_HOST}:${MLFLOW_DB_PORT}/${MLFLOW_DB_NAME}?sslmode=require"

# The auth config holds passwords, so only this user can read it. admin_password is
# used only on the first start, to create the admin; MLflow ignores it afterwards.
umask 077
MLFLOW_AUTH_CONFIG_PATH=/tmp/basic_auth.ini
cat > "$MLFLOW_AUTH_CONFIG_PATH" <<INI
[mlflow]
default_permission = READ
database_uri = $(ini_escape "$DB_URI")
admin_username = admin
admin_password = $(ini_escape "$ADMIN_PASSWORD")
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
grant_default_workspace_access = false
INI
export MLFLOW_AUTH_CONFIG_PATH

exec mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --workers 1 \
  --app-name basic-auth \
  --backend-store-uri "$DB_URI" \
  --artifacts-destination "s3://${MLFLOW_ARTIFACT_BUCKET}" \
  --serve-artifacts \
  --allowed-hosts "$MLFLOW_ALLOWED_HOSTS"
