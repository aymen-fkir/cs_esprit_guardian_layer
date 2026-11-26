#!/usr/bin/env bash

echo "[INFO] Starting database credentials generation..."
set -euo pipefail

# Resolve project root (parent of scripts/)
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Secrets directory
SECRETS_DIR="$PROJECT_ROOT/secrets"

# Create secrets directory
mkdir -p "$SECRETS_DIR"
chmod 700 "$SECRETS_DIR"

# Password length
PASSWORD_LENGTH=64

# Generate a cryptographically secure password
generate_password() {
    openssl rand -hex "$((PASSWORD_LENGTH / 2))"
}

# Database service roles
declare -A USERS=(
    [reader]="PASSWORD_READER"
    [raw_data_writer]="PASSWORD_RAW_DATA_WRITER"
    [processed_writer]="PASSWORD_PROCESSED_WRITER"
    [transform_writer]="PASSWORD_TRANSFORM_WRITER"
    [inference_writer]="PASSWORD_INFERENCE_WRITER"
    [training_writer]="PASSWORD_TRAINING_WRITER"
    [schema_owner]="PASSWORD_SCHEMA_OWNER"
    [mlflow_user]="PASSWORD_MLFLOW_USER"
)

echo "Generating PostgreSQL credentials..."

for ROLE in "${!USERS[@]}"; do
    ENV_NAME="${USERS[$ROLE]}"
    SECRET_FILE="$SECRETS_DIR/${ENV_NAME}.txt"

    PASSWORD="$(generate_password)"

    # Save password
    printf '%s' "$PASSWORD" > "$SECRET_FILE"

    # Restrict file permissions
    chmod 600 "$SECRET_FILE"

    # Export environment variable
    export "$ENV_NAME=$PASSWORD"

    echo "[OK] Generated credentials for: $ROLE"
done

echo
echo "Secrets stored in: $SECRETS_DIR"
echo "All credentials exported to the current script environment."
echo
echo "IMPORTANT: Source this script to keep variables exported:"
echo "source scripts/generate_db_secrets.sh"

echo "[SUCCESS] All database credentials generated."
echo "[INFO] Secrets directory: $SECRETS_DIR"
echo "[INFO] Exported variables:"
printf '  - %s\n' "${USERS[@]}"