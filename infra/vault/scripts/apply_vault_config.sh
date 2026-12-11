#!/usr/bin/env bash
# Idempotent HashiCorp Vault configuration & secret seeding script.
#
# Configures:
#   - AppRole auth method & KV v2 mount (secret/, max_versions=5)
#   - Policies & AppRoles:
#       guardian-app, brain-app, twin-app, rotator, kafka-broker, supabase-rotator
#   - Secrets:
#       secret/broker/kafka/{guardian,brain,twin,broker,admin,action_taker}
#       secret/broker/kafka/ca   (public OpenStack CA cert, readable by app roles)
#       secret/broker/kafka/tls  (full OpenStack CA key, keystore password, .p12 keystores; kafka-broker only)
#       secret/supabase_db_roles/{reader,raw_data_writer,processed_writer,transform_writer,
#                                 inference_writer,training_writer,schema_owner,mlflow_user}
#       secret/signing/guardian/{private,public} (Ed25519 verdict signing/verification keypair)
#       secret/mcp/guardian      (Guardian MCP mutual-TLS client cert & private key; guardian-app only)
#       secret/mcp/ca            (optional Twin MCP CA cert, triplet-ca.cert.pem, if present)
#       secret/comm/{owner}/{peer}/{public,private} (X25519 keypairs via rotate_keys.py)
#
# Requirements:
#   - Exported VAULT_ADDR, VAULT_TOKEN (admin), and VAULT_NAMESPACE (default: admin)
#   - CLI tools: vault, jq, base64
#
# Usage:
#   bash infra/vault/scripts/apply_vault_config.sh [--rotate-comm] [--skip-secrets] [--skip-verify]

set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
POLICY_DIR="$REPO_ROOT/infra/vault/policies"
SECRETS_DIR="$REPO_ROOT/secrets"
OPENSTACK_TLS_DIR="$SECRETS_DIR/kafka/openstack"

VAULT_KV_MOUNT="${VAULT_KV_MOUNT:-secret}"
export VAULT_NAMESPACE="${VAULT_NAMESPACE:-admin}"

ROTATE_COMM=false
SKIP_SECRETS=false
SKIP_VERIFY=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rotate-comm)
            ROTATE_COMM=true
            shift
            ;;
        --skip-secrets)
            SKIP_SECRETS=true
            shift
            ;;
        --skip-verify)
            SKIP_VERIFY=true
            shift
            ;;
        -h|--help)
            sed -n '2,23p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

read_trimmed_file() {
    local file_path="$1"
    if [[ ! -f "$file_path" ]]; then
        echo "[ERROR] Missing secret file: $file_path" >&2
        return 1
    fi
    tr -d '\r\n' < "$file_path"
}

check_prereqs() {
    local cmd
    for cmd in vault jq base64; do
        if ! command -v "$cmd" >/dev/null 2>&1; then
            echo "[ERROR] Required command not found: $cmd" >&2
            exit 1
        fi
    done

    if [[ -z "${VAULT_ADDR:-}" ]]; then
        echo "[ERROR] VAULT_ADDR is not set." >&2
        exit 1
    fi
    if [[ -z "${VAULT_TOKEN:-}" ]]; then
        echo "[ERROR] VAULT_TOKEN is not set." >&2
        exit 1
    fi

    echo "[INFO] Connecting to Vault at $VAULT_ADDR (namespace: $VAULT_NAMESPACE)..."
    if ! vault token lookup >/dev/null 2>&1; then
        echo "[ERROR] VAULT_TOKEN is invalid, expired, or cannot reach $VAULT_ADDR." >&2
        exit 1
    fi
    echo "[OK] Authenticated to Vault."
}

# -----------------------------------------------------------------------------
# 1. Enable Auth Methods & Secrets Engines (Idempotent)
# -----------------------------------------------------------------------------

configure_engines() {
    echo "[INFO] Ensuring AppRole auth method is enabled..."
    if ! vault auth list -format=json | jq -e 'has("approle/")' >/dev/null; then
        vault auth enable approle >/dev/null
        echo "[OK] Enabled auth/approle."
    else
        echo "[OK] auth/approle already enabled."
    fi

    echo "[INFO] Ensuring KV v2 secrets engine is mounted at ${VAULT_KV_MOUNT}/..."
    if ! vault secrets list -format=json | jq -e --arg m "${VAULT_KV_MOUNT}/" 'has($m)' >/dev/null; then
        vault secrets enable -path="$VAULT_KV_MOUNT" -version=2 kv >/dev/null
        echo "[OK] Enabled KV v2 at ${VAULT_KV_MOUNT}/."
    else
        echo "[OK] ${VAULT_KV_MOUNT}/ already mounted."
    fi

    vault write "${VAULT_KV_MOUNT}/config" max_versions=5 >/dev/null
    echo "[OK] Configured ${VAULT_KV_MOUNT}/ max_versions=5."
}

# -----------------------------------------------------------------------------
# 2. Apply Policies & AppRoles
# -----------------------------------------------------------------------------

ROLES=(
    guardian-app
    brain-app
    twin-app
    rotator
    kafka-broker
    supabase-rotator
)

configure_policies_and_roles() {
    echo "[INFO] Applying Vault policies and AppRoles..."
    local role policy_file
    for role in "${ROLES[@]}"; do
        policy_file="$POLICY_DIR/${role}.hcl"
        if [[ ! -f "$policy_file" ]]; then
            echo "[ERROR] Policy file not found: $policy_file" >&2
            exit 1
        fi
        vault policy write "$role" "$policy_file" >/dev/null
        vault write "auth/approle/role/${role}" \
            token_policies="$role" \
            token_ttl=15m \
            token_max_ttl=1h \
            secret_id_ttl=720h >/dev/null
        echo "[OK] Policy + AppRole configured: $role"
    done
}

# -----------------------------------------------------------------------------
# 3. Upload broker/kafka/* Secrets
# -----------------------------------------------------------------------------

upload_kafka_secrets() {
    echo "[INFO] Uploading Kafka broker SASL credentials to ${VAULT_KV_MOUNT}/broker/kafka/*..."
    local -A kafka_users=(
        [guardian]="kafka_client_password.txt"
        [brain]="kafka_brain_password.txt"
        [twin]="kafka_twin_password.txt"
        [broker]="kafka_broker_password.txt"
        [admin]="kafka_admin_password.txt"
        [action_taker]="kafka_action_taker_password.txt"
    )

    local user file_name password
    for user in guardian brain twin broker admin action_taker; do
        file_name="${kafka_users[$user]}"
        password="$(read_trimmed_file "$SECRETS_DIR/$file_name")"
        jq -n \
            --arg username "$user" \
            --arg password "$password" \
            '{username: $username, password: $password}' \
            | vault kv put -mount="$VAULT_KV_MOUNT" "broker/kafka/$user" - >/dev/null
        echo "[OK] Uploaded broker/kafka/$user"
    done

    echo "[INFO] Uploading OpenStack Kafka CA certificate to ${VAULT_KV_MOUNT}/broker/kafka/ca..."
    if [[ ! -f "$OPENSTACK_TLS_DIR/ca.crt" ]]; then
        echo "[ERROR] Missing OpenStack CA cert: $OPENSTACK_TLS_DIR/ca.crt" >&2
        exit 1
    fi
    jq -n --rawfile ca_crt "$OPENSTACK_TLS_DIR/ca.crt" '{ca_crt: $ca_crt}' \
        | vault kv put -mount="$VAULT_KV_MOUNT" "broker/kafka/ca" - >/dev/null
    echo "[OK] Uploaded broker/kafka/ca"

    echo "[INFO] Uploading OpenStack Kafka TLS bundle to ${VAULT_KV_MOUNT}/broker/kafka/tls..."
    local keystore_pw tls_json ks_file ks_base ks_key ks_b64
    keystore_pw="$(read_trimmed_file "$OPENSTACK_TLS_DIR/keystore_password.txt")"
    tls_json="$(
        jq -n \
            --rawfile ca_crt "$OPENSTACK_TLS_DIR/ca.crt" \
            --rawfile ca_key "$OPENSTACK_TLS_DIR/ca.key" \
            --arg keystore_password "$keystore_pw" \
            '{ca_crt: $ca_crt, ca_key: $ca_key, keystore_password: $keystore_password}'
    )"

    local ks_count=0
    for ks_file in "$OPENSTACK_TLS_DIR"/kafka-*.keystore.p12; do
        [[ -f "$ks_file" ]] || continue
        ks_base="$(basename "$ks_file" .keystore.p12)"
        ks_key="${ks_base//-/_}_keystore_p12_b64"
        ks_b64="$(base64 < "$ks_file" | tr -d '\r\n')"
        tls_json="$(jq --arg k "$ks_key" --arg v "$ks_b64" '. + {($k): $v}' <<< "$tls_json")"
        ks_count=$((ks_count + 1))
    done

    if [[ "$ks_count" -eq 0 ]]; then
        echo "[ERROR] No OpenStack broker keystores (kafka-*.keystore.p12) found in $OPENSTACK_TLS_DIR" >&2
        exit 1
    fi

    printf '%s' "$tls_json" \
        | vault kv put -mount="$VAULT_KV_MOUNT" "broker/kafka/tls" - >/dev/null
    echo "[OK] Uploaded broker/kafka/tls (CA + keystore password + $ks_count broker keystores)"
}

# -----------------------------------------------------------------------------
# 4. Upload supabase_db_roles/* Secrets (from existing secrets/PASSWORD_*.txt)
# -----------------------------------------------------------------------------

upload_supabase_secrets() {
    echo "[INFO] Uploading Supabase PostgreSQL role secrets to ${VAULT_KV_MOUNT}/supabase_db_roles/*..."
    local -A db_roles=(
        [reader]="PASSWORD_READER.txt"
        [raw_data_writer]="PASSWORD_RAW_DATA_WRITER.txt"
        [processed_writer]="PASSWORD_PROCESSED_WRITER.txt"
        [transform_writer]="PASSWORD_TRANSFORM_WRITER.txt"
        [inference_writer]="PASSWORD_INFERENCE_WRITER.txt"
        [training_writer]="PASSWORD_TRAINING_WRITER.txt"
        [schema_owner]="PASSWORD_SCHEMA_OWNER.txt"
        [mlflow_user]="PASSWORD_MLFLOW_USER.txt"
    )

    local role file_name password
    for role in reader raw_data_writer processed_writer transform_writer inference_writer training_writer schema_owner mlflow_user; do
        file_name="${db_roles[$role]}"
        password="$(read_trimmed_file "$SECRETS_DIR/$file_name")"
        jq -n \
            --arg username "$role" \
            --arg password "$password" \
            '{username: $username, password: $password}' \
            | vault kv put -mount="$VAULT_KV_MOUNT" "supabase_db_roles/$role" - >/dev/null
        echo "[OK] Uploaded supabase_db_roles/$role"
    done
}

# -----------------------------------------------------------------------------
# 5. Seed signing/guardian/{private,public} Ed25519 Verdict Signing Keypair
# -----------------------------------------------------------------------------

upload_verdict_signing_keys() {
    local local_key="$SECRETS_DIR/verdict_signing_key.pem"
    local priv_pem pub_pem fp

    if [[ -f "$local_key" ]]; then
        echo "[INFO] Uploading verdict Ed25519 signing keypair from $local_key to ${VAULT_KV_MOUNT}/signing/guardian/*..."
        priv_pem="$(cat "$local_key")"
        pub_pem="$(openssl pkey -in "$local_key" -pubout 2>/dev/null)"
    elif vault kv metadata get -mount="$VAULT_KV_MOUNT" "signing/guardian/private" >/dev/null 2>&1 \
        && vault kv metadata get -mount="$VAULT_KV_MOUNT" "signing/guardian/public" >/dev/null 2>&1; then
        echo "[OK] signing/guardian/{private,public} already exist in Vault."
        return 0
    else
        echo "[INFO] Generating Ed25519 verdict signing keypair in memory for ${VAULT_KV_MOUNT}/signing/guardian/*..."
        priv_pem="$(openssl genpkey -algorithm ED25519 2>/dev/null)"
        pub_pem="$(printf '%s\n' "$priv_pem" | openssl pkey -pubout 2>/dev/null)"
    fi

    fp="$(printf '%s' "$pub_pem" | sha256sum | awk '{print $1}')"

    jq -n \
        --arg private_key "$priv_pem" \
        --arg algorithm "Ed25519" \
        '{private_key: $private_key, algorithm: $algorithm}' \
        | vault kv put -mount="$VAULT_KV_MOUNT" "signing/guardian/private" - >/dev/null

    jq -n \
        --arg public_key "$pub_pem" \
        --arg algorithm "Ed25519" \
        --arg fingerprint "$fp" \
        '{public_key: $public_key, algorithm: $algorithm, fingerprint: $fingerprint}' \
        | vault kv put -mount="$VAULT_KV_MOUNT" "signing/guardian/public" - >/dev/null

    unset priv_pem pub_pem fp
    echo "[OK] Uploaded signing/guardian/{private,public} (Ed25519)."
}

# -----------------------------------------------------------------------------
# 5b. Upload mcp/guardian (and optional mcp/ca) Mutual-TLS Client Credentials
# -----------------------------------------------------------------------------

upload_mcp_secrets() {
    local cert_file="$SECRETS_DIR/guardian.cert.pem"
    local key_file="$SECRETS_DIR/guardian.key.pem"
    local ca_file="$SECRETS_DIR/triplet-ca.cert.pem"

    if [[ ! -f "$cert_file" || ! -f "$key_file" ]]; then
        echo "[ERROR] Missing Guardian MCP mTLS files: expected $cert_file and $key_file" >&2
        return 1
    fi

    echo "[INFO] Uploading Guardian MCP mTLS certificate & key to ${VAULT_KV_MOUNT}/mcp/guardian..."
    jq -n \
        --rawfile cert_pem "$cert_file" \
        --rawfile key_pem "$key_file" \
        '{cert_pem: $cert_pem, key_pem: $key_pem}' \
        | vault kv put -mount="$VAULT_KV_MOUNT" "mcp/guardian" - >/dev/null
    echo "[OK] Uploaded mcp/guardian"

    if [[ -f "$ca_file" ]]; then
        echo "[INFO] Uploading Twin MCP CA certificate to ${VAULT_KV_MOUNT}/mcp/ca..."
        jq -n --rawfile ca_cert "$ca_file" '{ca_cert: $ca_cert}' \
            | vault kv put -mount="$VAULT_KV_MOUNT" "mcp/ca" - >/dev/null
        echo "[OK] Uploaded mcp/ca"
    else
        echo "[INFO] Skipping mcp/ca ($ca_file not found)."
    fi
}

# -----------------------------------------------------------------------------
# 6. Seed comm/* X25519 Communication Keypairs via rotate_keys.py
# -----------------------------------------------------------------------------

seed_comm_keys() {
    local needs_seed="$ROTATE_COMM"
    local overlap=3600

    if [[ "$needs_seed" == "false" ]]; then
        local a b
        for a in guardian twin brain; do
            for b in guardian twin brain; do
                [[ "$a" == "$b" && "$a" != "guardian" ]] && continue
                if ! vault kv metadata get -mount="$VAULT_KV_MOUNT" "comm/$a/$b/public" >/dev/null 2>&1 \
                    || ! vault kv metadata get -mount="$VAULT_KV_MOUNT" "comm/$a/$b/private" >/dev/null 2>&1; then
                    needs_seed=true
                    overlap=0
                    break 2
                fi
            done
        done
    fi

    if [[ "$needs_seed" == "false" ]]; then
        echo "[OK] All comm/* keypairs already exist (pass --rotate-comm to rotate them)."
        return 0
    fi

    echo "[INFO] Seeding/rotating comm/* X25519 keypairs via rotate_keys.py (overlap=${overlap}s)..."
    local rotator_role_id rotator_secret_id
    rotator_role_id="$(vault read -field=role_id auth/approle/role/rotator/role-id)"
    rotator_secret_id="$(vault write -f -field=secret_id auth/approle/role/rotator/secret-id ttl=5m num_uses=1)"

    local py_cmd=()
    if command -v uv >/dev/null 2>&1; then
        py_cmd=(uv run --project "$REPO_ROOT" python)
    else
        py_cmd=(python3)
    fi

    ROTATOR_ROLE_ID="$rotator_role_id" \
    ROTATOR_SECRET_ID="$rotator_secret_id" \
    ROTATION_OVERLAP_SECONDS="$overlap" \
    "${py_cmd[@]}" "$REPO_ROOT/infra/vault/scripts/rotate_keys.py"
    echo "[OK] comm/* X25519 keypairs updated."
}

# -----------------------------------------------------------------------------
# 6. RBAC Isolation Verification
# -----------------------------------------------------------------------------

_approle_temp_token() {
    local role="$1"
    local role_id secret_id
    role_id="$(vault read -field=role_id "auth/approle/role/${role}/role-id")"
    secret_id="$(vault write -f -field=secret_id "auth/approle/role/${role}/secret-id" ttl=2m num_uses=1)"
    jq -n --arg r "$role_id" --arg s "$secret_id" '{role_id: $r, secret_id: $s}' \
        | vault write -field=token auth/approle/login -
}

_revoke_token() {
    local tok="$1"
    VAULT_TOKEN="$tok" vault token revoke -self >/dev/null 2>&1 || true
}

_assert_can_read() {
    local role="$1" tok="$2" path="$3"
    if ! VAULT_TOKEN="$tok" vault kv get -mount="$VAULT_KV_MOUNT" "$path" >/dev/null 2>&1; then
        echo "[FAIL] Expected $role to READ $path, but it was denied/missing!" >&2
        return 1
    fi
}

_assert_cannot_read() {
    local role="$1" tok="$2" path="$3"
    if VAULT_TOKEN="$tok" vault kv get -mount="$VAULT_KV_MOUNT" "$path" >/dev/null 2>&1; then
        echo "[FAIL] Security violation: $role WAS ALLOWED to read $path!" >&2
        return 1
    fi
}

_assert_can_list_metadata() {
    local role="$1" tok="$2" path="$3"
    if ! VAULT_TOKEN="$tok" vault kv list -mount="$VAULT_KV_MOUNT" "$path" >/dev/null 2>&1; then
        echo "[FAIL] Expected $role to LIST metadata at $path, but it failed!" >&2
        return 1
    fi
}

verify_rbac() {
    echo "[INFO] Verifying AppRole RBAC isolation..."
    local tok

    # guardian-app
    tok="$(_approle_temp_token guardian-app)"
    _assert_can_read guardian-app "$tok" "broker/kafka/guardian"
    _assert_can_read guardian-app "$tok" "broker/kafka/action_taker"
    _assert_can_read guardian-app "$tok" "broker/kafka/ca"
    _assert_can_read guardian-app "$tok" "supabase_db_roles/reader"
    _assert_can_read guardian-app "$tok" "supabase_db_roles/mlflow_user"
    _assert_can_read guardian-app "$tok" "comm/guardian/twin/private"
    _assert_can_read guardian-app "$tok" "comm/guardian/guardian/private"
    _assert_can_read guardian-app "$tok" "comm/guardian/guardian/public"
    _assert_can_read guardian-app "$tok" "comm/twin/guardian/public"
    _assert_can_read guardian-app "$tok" "signing/guardian/private"
    _assert_can_read guardian-app "$tok" "signing/guardian/public"
    _assert_can_read guardian-app "$tok" "mcp/guardian"
    _assert_cannot_read guardian-app "$tok" "broker/kafka/brain"
    _assert_cannot_read guardian-app "$tok" "broker/kafka/twin"
    _assert_cannot_read guardian-app "$tok" "broker/kafka/tls"
    _assert_cannot_read guardian-app "$tok" "broker/kafka/admin"
    _assert_cannot_read guardian-app "$tok" "comm/brain/guardian/private"
    _revoke_token "$tok"
    echo "[OK] Verified guardian-app isolation."

    # brain-app
    tok="$(_approle_temp_token brain-app)"
    _assert_can_read brain-app "$tok" "broker/kafka/brain"
    _assert_can_read brain-app "$tok" "broker/kafka/ca"
    _assert_can_read brain-app "$tok" "comm/brain/guardian/private"
    _assert_can_read brain-app "$tok" "comm/guardian/brain/public"
    _assert_can_read brain-app "$tok" "signing/guardian/public"
    _assert_cannot_read brain-app "$tok" "signing/guardian/private"
    _assert_cannot_read brain-app "$tok" "mcp/guardian"
    _assert_cannot_read brain-app "$tok" "broker/kafka/guardian"
    _assert_cannot_read brain-app "$tok" "broker/kafka/twin"
    _assert_cannot_read brain-app "$tok" "broker/kafka/tls"
    _assert_cannot_read brain-app "$tok" "supabase_db_roles/reader"
    _assert_cannot_read brain-app "$tok" "comm/guardian/brain/private"
    _revoke_token "$tok"
    echo "[OK] Verified brain-app isolation."

    # twin-app
    tok="$(_approle_temp_token twin-app)"
    _assert_can_read twin-app "$tok" "broker/kafka/twin"
    _assert_can_read twin-app "$tok" "broker/kafka/ca"
    _assert_can_read twin-app "$tok" "comm/twin/guardian/private"
    _assert_can_read twin-app "$tok" "comm/guardian/twin/public"
    _assert_can_read twin-app "$tok" "signing/guardian/public"
    _assert_cannot_read twin-app "$tok" "signing/guardian/private"
    _assert_cannot_read twin-app "$tok" "mcp/guardian"
    _assert_cannot_read twin-app "$tok" "broker/kafka/guardian"
    _assert_cannot_read twin-app "$tok" "broker/kafka/brain"
    _assert_cannot_read twin-app "$tok" "broker/kafka/tls"
    _assert_cannot_read twin-app "$tok" "supabase_db_roles/reader"
    _assert_cannot_read twin-app "$tok" "comm/guardian/twin/private"
    _revoke_token "$tok"
    echo "[OK] Verified twin-app isolation."

    # kafka-broker
    tok="$(_approle_temp_token kafka-broker)"
    _assert_can_read kafka-broker "$tok" "broker/kafka/ca"
    _assert_can_read kafka-broker "$tok" "broker/kafka/tls"
    _assert_can_read kafka-broker "$tok" "broker/kafka/broker"
    _assert_can_read kafka-broker "$tok" "broker/kafka/guardian"
    _assert_can_read kafka-broker "$tok" "broker/kafka/brain"
    _assert_can_read kafka-broker "$tok" "broker/kafka/twin"
    _assert_cannot_read kafka-broker "$tok" "supabase_db_roles/reader"
    _assert_cannot_read kafka-broker "$tok" "comm/guardian/twin/private"
    _revoke_token "$tok"
    echo "[OK] Verified kafka-broker isolation."

    # supabase-rotator (write-only on supabase_db_roles/*)
    tok="$(_approle_temp_token supabase-rotator)"
    _assert_can_list_metadata supabase-rotator "$tok" "supabase_db_roles"
    _assert_cannot_read supabase-rotator "$tok" "supabase_db_roles/reader"
    _assert_cannot_read supabase-rotator "$tok" "broker/kafka/guardian"
    _revoke_token "$tok"
    echo "[OK] Verified supabase-rotator isolation (write-only)."

    # rotator (write-only on comm/*)
    tok="$(_approle_temp_token rotator)"
    _assert_can_list_metadata rotator "$tok" "comm"
    _assert_cannot_read rotator "$tok" "comm/guardian/twin/private"
    _assert_cannot_read rotator "$tok" "supabase_db_roles/reader"
    _revoke_token "$tok"
    echo "[OK] Verified rotator isolation (write-only)."
}

# -----------------------------------------------------------------------------
# 7. Summary (non-secret Role IDs only)
# -----------------------------------------------------------------------------

print_role_ids() {
    echo
    echo "============================================================"
    echo " AppRole Role IDs (safe identifiers; never commit secret_id)"
    echo "============================================================"
    local role rid
    for role in "${ROLES[@]}"; do
        rid="$(vault read -field=role_id "auth/approle/role/${role}/role-id")"
        printf '  %-18s role_id = %s\n' "$role" "$rid"
    done
    echo
    echo "To issue a short-lived secret_id for a role (e.g. supabase-rotator):"
    echo "  vault write -f -field=secret_id auth/approle/role/supabase-rotator/secret-id"
}

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

check_prereqs
configure_engines
configure_policies_and_roles

if [[ "$SKIP_SECRETS" == "false" ]]; then
    upload_kafka_secrets
    upload_supabase_secrets
    upload_verdict_signing_keys
    upload_mcp_secrets
    seed_comm_keys
else
    echo "[INFO] Skipping secret uploads (--skip-secrets)."
fi

if [[ "$SKIP_VERIFY" == "false" && "$SKIP_SECRETS" == "false" ]]; then
    verify_rbac
fi

print_role_ids
echo "[SUCCESS] Vault configuration applied."
