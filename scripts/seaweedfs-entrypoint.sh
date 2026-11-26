#!/bin/sh
# Starts SeaweedFS as the local S3 stand-in for Supabase Storage (#138, local testing
# only). SeaweedFS takes S3 keys from a JSON identity file, not from env vars, so this
# script writes that file from the two Docker secrets and then starts the server.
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
  # the value goes into JSON unescaped, so quotes and backslashes are refused
  case "$secret_value" in
    *\"* | *\\*)
      echo "ERROR: $secret_file must not contain quotes or backslashes." >&2
      exit 1
      ;;
  esac
  printf '%s' "$secret_value"
}

ACCESS_KEY="$(read_secret /run/secrets/s3_access_key)"
SECRET_KEY="$(read_secret /run/secrets/s3_secret_key)"

# readable by this container's user only
umask 077
cat > /tmp/s3.json <<JSON
{
  "identities": [
    {
      "name": "mlflow",
      "credentials": [{"accessKey": "$ACCESS_KEY", "secretKey": "$SECRET_KEY"}],
      "actions": ["Admin", "Read", "Write", "List", "Tagging"]
    }
  ]
}
JSON

exec weed server -dir=/data -s3 -s3.port=8333 -s3.config=/tmp/s3.json
