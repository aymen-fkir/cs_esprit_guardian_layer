#!/usr/bin/env bash
# Generate PostgreSQL service role passwords, export them in the current shell,
# save them to <repo_root>/secrets/PASSWORD_*.txt, and push them directly to
# HashiCorp Vault under secret/supabase_db_roles/<role> using the dedicated
# `supabase-rotator` AppRole.
#
# Usage (source so PASSWORD_* remain exported for 01_create_users_supa_base.sql):
#   export VAULT_ADDR="https://<your-vault>:8200"
#   export VAULT_NAMESPACE="admin"
#   export SUPABASE_ROTATOR_ROLE_ID="<role-id>"
#   export SUPABASE_ROTATOR_SECRET_ID="<secret-id>"
#   source infra/supabase/generate_db_secrets.sh

_gen_db_is_sourced=0
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    _gen_db_is_sourced=1
fi

_gen_db_fail() {
    local was_sourced="${_gen_db_is_sourced:-0}"
    echo "[ERROR] $*" >&2
    if [[ -n "${_SUPABASE_ROTATOR_TOKEN:-}" ]]; then
        VAULT_TOKEN="$_SUPABASE_ROTATOR_TOKEN" \
            VAULT_NAMESPACE="${VAULT_NAMESPACE:-admin}" \
            vault token revoke -self >/dev/null 2>&1 || true
    fi
    unset _SUPABASE_ROTATOR_TOKEN _gen_db_is_sourced
    unset -f _gen_db_run _gen_db_fail
    if [[ "$was_sourced" -eq 1 ]]; then
        return 1
    fi
    exit 1
}

_gen_db_run() {
    echo "[INFO] Starting database credentials generation..."

    local script_dir project_root secrets_dir password_length vault_mount vault_ns
    script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    project_root="$(cd -- "$script_dir/../.." && pwd)"
    secrets_dir="$project_root/secrets"
    password_length=64
    vault_mount="${VAULT_KV_MOUNT:-secret}"
    vault_ns="${VAULT_NAMESPACE:-admin}"

    # Verify required CLI tools upfront
    local cmd
    for cmd in openssl vault jq; do
        if ! command -v "$cmd" >/dev/null 2>&1; then
            echo "[ERROR] Required command not found: $cmd" >&2
            return 1
        fi
    done

    # Verify required Vault rotator credentials BEFORE touching any local files
    if [[ -z "${VAULT_ADDR:-}" ]]; then
        echo "[ERROR] VAULT_ADDR is not set." >&2
        return 1
    fi
    if [[ -z "${SUPABASE_ROTATOR_ROLE_ID:-}" || -z "${SUPABASE_ROTATOR_SECRET_ID:-}" ]]; then
        echo "[ERROR] SUPABASE_ROTATOR_ROLE_ID and SUPABASE_ROTATOR_SECRET_ID must be exported." >&2
        return 1
    fi

    # Authenticate with dedicated `supabase-rotator` AppRole via stdin JSON
    echo "[INFO] Authenticating to Vault with supabase-rotator AppRole..."
    _SUPABASE_ROTATOR_TOKEN="$(
        jq -n \
            --arg role_id "$SUPABASE_ROTATOR_ROLE_ID" \
            --arg secret_id "$SUPABASE_ROTATOR_SECRET_ID" \
            '{role_id: $role_id, secret_id: $secret_id}' \
        | VAULT_NAMESPACE="$vault_ns" vault write -field=token auth/approle/login -
    )" || {
        echo "[ERROR] Vault AppRole login failed for supabase-rotator. No local secrets were modified." >&2
        return 1
    }

    if [[ -z "$_SUPABASE_ROTATOR_TOKEN" ]]; then
        echo "[ERROR] Vault returned an empty token for supabase-rotator." >&2
        return 1
    fi

    # Create secrets directory
    mkdir -p "$secrets_dir" || return 1
    chmod 700 "$secrets_dir" || return 1

    # Database service roles (must match infra/supabase/01_create_users_supa_base.sql)
    local -A users=(
        [reader]="PASSWORD_READER"
        [raw_data_writer]="PASSWORD_RAW_DATA_WRITER"
        [processed_writer]="PASSWORD_PROCESSED_WRITER"
        [transform_writer]="PASSWORD_TRANSFORM_WRITER"
        [inference_writer]="PASSWORD_INFERENCE_WRITER"
        [training_writer]="PASSWORD_TRAINING_WRITER"
        [schema_owner]="PASSWORD_SCHEMA_OWNER"
        [mlflow_user]="PASSWORD_MLFLOW_USER"
    )

    echo "Generating PostgreSQL credentials and syncing to Vault (${vault_mount}/supabase_db_roles/*)..."

    local role env_name secret_file password
    for role in "${!users[@]}"; do
        env_name="${users[$role]}"
        secret_file="$secrets_dir/${env_name}.txt"

        password="$(openssl rand -hex "$((password_length / 2))")" || return 1

        # Push directly to Vault via stdin JSON (never pass secrets as CLI args
        # and never overwrite the caller's VAULT_TOKEN)
        if ! jq -n \
            --arg username "$role" \
            --arg password "$password" \
            '{username: $username, password: $password}' \
            | VAULT_TOKEN="$_SUPABASE_ROTATOR_TOKEN" \
              VAULT_NAMESPACE="$vault_ns" \
              vault kv put -mount="$vault_mount" "supabase_db_roles/$role" - >/dev/null
        then
            echo "[ERROR] Failed to write secret/supabase_db_roles/$role to Vault." >&2
            return 1
        fi

        # Save password locally with restricted permissions
        printf '%s' "$password" > "$secret_file" || return 1
        chmod 600 "$secret_file" || return 1

        # Export environment variable for 01_create_users_supa_base.sql
        export "$env_name=$password"

        echo "[OK] Generated & synced to Vault: $role"
    done

    # Revoke the short-lived rotator token now that all writes succeeded
    VAULT_TOKEN="$_SUPABASE_ROTATOR_TOKEN" \
        VAULT_NAMESPACE="$vault_ns" \
        vault token revoke -self >/dev/null 2>&1 || true
    unset _SUPABASE_ROTATOR_TOKEN

    echo
    echo "Secrets stored locally in: $secrets_dir"
    echo "Secrets updated in Vault at: ${vault_mount}/supabase_db_roles/<role>"
    echo "All credentials exported to the current shell environment."
    echo
    echo "IMPORTANT: Source this script to keep variables exported:"
    echo "  source infra/supabase/generate_db_secrets.sh"
    echo "Then apply the roles in PostgreSQL:"
    echo "  psql \"\$DATABASE_URL\" -v ON_ERROR_STOP=1 -f infra/supabase/01_create_users_supa_base.sql"
    echo
    echo "[SUCCESS] All database credentials generated and synced to Vault."
    echo "[INFO] Exported variables:"
    printf '  - %s\n' "${users[@]}"
}

if ! _gen_db_run; then
    _gen_db_fail "Database credential generation aborted."
else
    unset -f _gen_db_run _gen_db_fail
    unset _gen_db_is_sourced _SUPABASE_ROTATOR_TOKEN
fi
