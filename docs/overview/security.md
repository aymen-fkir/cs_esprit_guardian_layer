# Security and zero trust

## Threat model in one paragraph

Readings arrive from an untrusted edge. They may be forged, replayed, out of physical range,
silent, spoofed by neighbouring devices, or simply not sensor data at all. The Guardian must
 reject such readings **before** the City Brain can act on them, and must be able to prove later
which verdict was issued for which reading. Nothing depends on network location being safe.

## Inbound authentication

- The Twin signs a canonical representation of each payload (sorted compact JSON, excluding
  `sig`) with a per-device Ed25519 private key. In the mock, keys are derived deterministically
  as `sha256("guardian-mock-twin:<seed>:<did>")`; the public keys are served over MCP by
  `get_device_key()`.
- `guardian_layer/consumer_producer/kafka_consumer/jobs/sensor_validation/auth/verifier.py::Ed25519SignatureVerifier`
  verifies the signature. `key_providers.py` selects keys from Vault files, Twin MCP, or both
  (`KEY_SOURCE = vault | mcp | vault_then_mcp`, default `mcp`), and retries with refreshed keys to
  tolerate rotation.
- A failed signature is rejected to the DLQ with `E200_BAD_SIGNATURE` / `E201_UNKNOWN_DEVICE` and
  never reaches the Brain.

## Outbound trust verdicts

`consumer_producer/kafka_consumer/shared/confirmation.py` is the authoritative implementation:

- `VerdictSigner.sign_canonical()` signs sorted compact JSON over eight canonical fields:
  `device_id`, `expires_at`, `issued_at`, `reading_id`, `reasons`, `state`, `trust`, `verdict_id`.
  It returns the base64 signature and `sha256(sig)[:16]` as `sig_hash`.
- `build_confirmation_verdict()` fills the full payload: `state` is `TRUSTED` or `UNTRUSTED`,
  `trusted` is a boolean, `trust` defaults to 0.97/0.02 (or `round(1−score, 2)`), `reasons[]`
  carries the anomaly label and `expires_at` uses `VERDICT_TTL_SECONDS` (default 60 s).
- `verify_confirmation_verdict()` re-checks `sig_hash`, the presence of the canonical fields and
  the Ed25519 signature; the City Brain calls this before acting.
- Signing keys come from `{VAULT_SECRETS_DIR}/signing/guardian/private.{json,pem}` in production
  and from a Docker secret or `secrets/verdict_signing_key.pem` in development. The signer
  hot-reloads when the file's mtime changes.

Trust semantics in the mock Brain (`mocks/brain/brain_service.py`):

| Verdict | Brain behaviour |
|---|---|
| `TRUSTED` | execute normal optimisation: `set_valve("optimal_flow")`, `set_signal_plan("green_wave")`, `switch_grid("balanced")` |
| `UNTRUSTED` | open flood valves, dispatch maintenance or trigger cyber containment, recorded as an `IncidentReport` |

Readings wait in `WAITING_FOR_GUARDIAN_TRUST` until a verdict arrives — the NIST SP 800-207
holding state.

## Transport encryption (JWE)

`guardian_layer/utils/crypto/jwe_codec.py` and `jwe_keyring.py` implement RFC 7516 compact and
JSON envelopes with RSA-OAEP(-256), ECDH-ES and X25519 key agreement and AES-GCM/CBC-HS content
encryption.

`VaultJweKeyRing` uses **directional** keys rendered by the Vault Agent:

| Direction | Vault path | Use |
|---|---|---|
| Inbound private | `comm/guardian/<peer>/private` (+ `private.prev`) | decrypt payloads from `twin` / `brain` |
| Outbound public | `comm/<peer>/guardian/public` (+ `public.prev`) | encrypt for `twin` / `brain` |

Rotation keeps retired keys for a 3600 s grace period and respects `active_after` overlap.
Activation is gated by `ENVIRONMENT=prod` plus `JWE_DECRYPT`, `JWE_ENCRYPT_OUTPUT` and
`JWE_ENCRYPT_CONFIRMATION` flags — all off in development.

## Vault, identities and least privilege

- Vault Agent sidecars authenticate with AppRole and poll KV v2 every 30 s using
  `infra/vault/agent/agent.hcl`, writing current **and previous** secret versions into a shared
  volume mounted read-only in Flink containers.
- AppRoles/policies: `guardian-app`, `brain-app`, `twin-app`, `rotator`, `kafka-broker`,
  `supabase-rotator`; token TTL 15 m / max 1 h, secret-id TTL 720 h.
- `infra/vault/scripts/rotate_keys.py` runs daily at 02:00 via a systemd timer, with a 1 h
  overlap; `notify-rotation.sh` fires a fire-and-forget HTTP POST when a watched template changes.
- Secrets for passwords, JWE keys, signing keys, mTLS certs and webhook keys are files under
  `secrets/` (git-ignored) or Vault paths — never literals in Compose or source.
- Kafka ACLs: `User:twin` writes ingest and reads confirmation; `User:guardian` reads
  ingest/validated/verification and writes validated/anomaly/confirmation/DLQ/verification;
  `User:brain` reads confirmation; `User:action_taker` reads anomaly/DLQ. Consumer groups are
  scoped by prefix.
- Database: per-service roles (`transform_writer`, `inference_writer`) and row-level security;
  details in [`SupabaseDatabaseConfig.md`](../SupabaseDatabaseConfig.md) and
  [`SupabaseBucketConfig.md`](../SupabaseBucketConfig.md).
- MCP calls use mutual TLS (TLS ≥1.3) with CA/cert/key from Vault, Docker secrets or `secrets/dev/`.

## Related

[Architecture](architecture.md) · [Vault operations](../deployment/vault.md) ·
[Secrets and Vault setup](../getting-started/secrets-and-vault.md) ·
[Topics and ACLs](../reference/kafka-topics.md)
