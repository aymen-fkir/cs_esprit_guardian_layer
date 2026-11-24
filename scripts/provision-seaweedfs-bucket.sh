#!/bin/sh
# Creates the MLflow artifact bucket in the local SeaweedFS S3 stand-in (#138). Uses
# curl's built-in AWS SigV4 signing, so no S3 client is needed. Safe to rerun: a bucket
# that already exists counts as success.
set -eu

read_secret() {
  secret_file="$1"
  if [ ! -f "$secret_file" ]; then
    echo "ERROR: missing Docker secret $secret_file" >&2
    exit 1
  fi
  secret_value="$(tr -d '\r\n' < "$secret_file")"
  if [ -z "$secret_value" ]; then
    echo "ERROR: $secret_file must not be empty." >&2
    exit 1
  fi
  printf '%s' "$secret_value"
}

ACCESS_KEY="$(read_secret /run/secrets/s3_access_key)"
SECRET_KEY="$(read_secret /run/secrets/s3_secret_key)"

status="$(curl --silent --show-error --output /tmp/response --write-out '%{http_code}' \
  --aws-sigv4 "aws:amz:${S3_REGION}:s3" --user "${ACCESS_KEY}:${SECRET_KEY}" \
  --request PUT "${S3_ENDPOINT_URL}/${S3_BUCKET}")"

case "$status" in
  200)
    echo "Created bucket ${S3_BUCKET}."
    ;;
  409)
    # BucketAlreadyExists / BucketAlreadyOwnedByYou
    echo "Bucket ${S3_BUCKET} already exists."
    ;;
  *)
    echo "ERROR: creating bucket ${S3_BUCKET} returned HTTP ${status}:" >&2
    cat /tmp/response >&2
    exit 1
    ;;
esac
