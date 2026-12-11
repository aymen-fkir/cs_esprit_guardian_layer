# Secrets and Vault

## File-based secrets

Passwords for PostgreSQL, Kafka, Grafana, InfluxDB, Elasticsearch and OpenSearch are mounted as
Docker secrets from `secrets/*.txt`. The generation loop is in
[Local setup, step 3](local-setup.md#3-generate-secrets). Never commit these files.

Additional files with non-random content:

| File | Content |
|---|---|
| `secrets/opensearch_fluentbit.conf` | one line: `@SET OPENSEARCH_PASSWORD=<password>` |
| `secrets/opensearch_ca.pem` | Aiven project CA certificate |
| `secrets/postgres_grafana_password.txt` | Supabase `reader` password for Grafana |
| `secrets/opensearch_grafana_password.txt` | OpenSearch Grafana reader password |
| `secrets/influxdb_username.txt`, `influxdb_password.txt`, `influxdb_token.txt` | InfluxDB init and Flink sink (same token for both) |
| `secrets/s3_access_key.txt`, `s3_secret_key.txt` | Supabase Storage access for training datasets |
| `secrets/mlflow_webhook_secret.txt`, `mlflow_webhook_encryption_key.txt` | HMAC and payload encryption for MLflow webhooks |
| `secrets/airflow_webhook_password.txt`, `supabase_deploy_password.txt` | Airflow REST and deploy credentials |

## Vault Agent for Flink

To enable live key fetching and rotation, create the AppRole credentials:

```bash
mkdir -p vault/secrets
printf '%s' "<approle-role-id>" > vault/secrets/role_id
printf '%s' "<approle-secret-id>" > vault/secrets/secret_id
chmod 600 vault/secrets/role_id vault/secrets/secret_id
```

Then set in `.env`:

| Variable | Purpose |
|---|---|
| `VAULT_ADDR` | Vault server address |
| `VAULT_NAMESPACE` | `admin` for HCP Vault |
| `ENVIRONMENT=prod` | activates JWE decryption/signature checks |
| `GUARDIAN_ROTATION_URL` / `ROTATION_WEBHOOK_URL` | optional rotation notification targets |

The `vault-agent` sidecar in `compose/services/compose.processing.yml`:

- authenticates with AppRole;
- polls KV v2 every **30 s** using `infra/vault/agent/agent.hcl`;
- renders current and previous versions of each secret (e.g. `public.prev.json`) into the shared
  `vault_keys` volume, mounted read-only at `/vault/secrets` in Flink containers;
- notifies services with a fire-and-forget HTTP `POST` (`{"rotation": true, ...}`) whenever a
  watched secret changes.

## Rendered key paths

| Purpose | Path |
|---|---|
| Decrypt inbound JWE (active only with `ENVIRONMENT=prod` and `JWE_DECRYPT=true`) | `comm/guardian/twin/private`, `comm/guardian/brain/private` |
| Encrypt outbound JWE (`EncryptJwe` / `Orchestrator.encrypt_for_peer`) | `comm/twin/guardian/public`, `comm/brain/guardian/public` |
| Sign trust verdicts | `signing/guardian/private` |
| Verify verdicts | `signing/guardian/public` |
| MCP mTLS | `mcp/ca`, `mcp/guardian/guardian.crt` / `.key` |
| Kafka | `broker/kafka/ca.crt`, `guardian.password`, `action_taker.password` |

The Twin has its own agent (`twin-agent.hcl`) rendering its public key, the verdict verification
key, the Kafka CA and `twin.password`.

## Policies and rotation

`infra/vault/scripts/apply_vault_config.sh` enables AppRole and KV v2 (`max_versions=5`), creates
six policies/AppRoles (`guardian-app`, `brain-app`, `twin-app`, `rotator`, `kafka-broker`,
`supabase-rotator`), seeds SASL passwords, TLS material, the Ed25519 signing pair and directional
comm keys, then runs an RBAC isolation check.

`infra/vault/scripts/rotate_keys.py` runs daily at 02:00 through `key-rotation.timer`, uses a
3600 s overlap so old and new keys are both accepted, and posts failure notifications to service
webhooks. Detailed operational reference: [Vault](../deployment/vault.md) and
[Security](../overview/security.md).

## Related

[Local setup](local-setup.md) · [Configuration](configuration.md) ·
[Compose topology](../deployment/compose-topology.md)
