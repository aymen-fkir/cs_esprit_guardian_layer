# Vault operations

## Components

| Path | Role |
|---|---|
| `infra/vault/scripts/apply_vault_config.sh` | enable AppRole + KV v2 (`max_versions=5`), create policies/AppRoles, seed secrets, verify RBAC isolation |
| `infra/vault/agent/agent.hcl` | Guardian Agent template: comm current/previous, signing key, mTLS certs, Kafka CA/passwords |
| `infra/vault/agent/twin-agent.hcl` | Twin Agent template: Twin public key, verdict verification key, Kafka CA, `twin.password` |
| `infra/vault/policies/*.hcl` | `guardian-app`, `brain-app`, `twin-app`, `rotator`, `kafka-broker`, `supabase-rotator` |
| `infra/vault/scripts/rotate_keys.py` | daily rotation with overlap |
| `infra/vault/systemd/key-rotation.{service,timer}` | `OnCalendar=*-*-* 02:00:00`, `Persistent=true`, 300 s random delay |
| `infra/vault/agent/notify-rotation.sh` | fire-and-forget POST on template re-render |

## Authentication

AppRole with `token_ttl=15m`, `token_max_ttl=1h`, `secret_id_ttl=720h`. Credentials are files:
`vault/secrets/role_id` and `vault/secrets/secret_id` (chmod 600). Set `VAULT_ADDR` and, for HCP
Vault, `VAULT_NAMESPACE=admin`. In production set `ENVIRONMENT=prod` to activate JWE decryption
and signature checks.

## Rendered material

Agent templates poll KV v2 every 30 s and render **current and previous** versions so rotation
does not break in-flight messages. Permission 0640 for private material, 0644 for public, setgid
group 9999 for Flink (10001 for the Twin).

Paths:

| Secret | Vault path |
|---|---|
| Inbound JWE private | `comm/guardian/<peer>/private` + `private.prev` |
| Outbound JWE public | `comm/<peer>/guardian/public` + `public.prev` |
| Verdict signing | `signing/guardian/private`, `signing/guardian/public` |
| MCP mTLS | `mcp/ca`, `mcp/guardian/guardian.*` |
| Kafka | `broker/kafka/ca.crt`, `guardian.password`, `action_taker.password`, `twin.password` |
| Directional communication keys | pairs among `guardian`, `twin`, `brain` plus `guardian→guardian`, each with `kid`, `created_at`, `active_after`, `fingerprint = sha256(pub)` |

## Rotation

`rotate_keys.py` uses `ROTATION_OVERLAP_SECONDS=3600` by default: retired keys stay usable for one
hour so messages encrypted with the old key still decrypt. `notify-rotation.sh` posts
`{"rotation": true, "event": "key_rotated", "channel": ..., "kid": ..., "timestamp": ...}` with a
2 s timeout to `GUARDIAN_ROTATION_URL` / `ROTATION_WEBHOOK_URL` when a watched template renders.

## Setup

```bash
mkdir -p vault/secrets
printf '%s' "<approle-role-id>" > vault/secrets/role_id
printf '%s' "<approle-secret-id>" > vault/secrets/secret_id
chmod 600 vault/secrets/role_id vault/secrets/secret_id
```

## Related

[Secrets and Vault](../getting-started/secrets-and-vault.md) ·
[Security](../overview/security.md) · [Compose topology](compose-topology.md)
