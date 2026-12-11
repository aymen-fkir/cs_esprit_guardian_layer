# Sensor-validation pipeline

**Job:** `sensor-validation-pipeline` · **Entry:**
`src/guardian_layer/consumer_producer/kafka_consumer/job.py::main` ·
**Consumes:** `telemetry-ingest` (group `guardian-processor`) ·
**Produces:** `telemetry-validated`, `telemetry-dlq`, `processed_readings`.

This is the untrusted-ingestion gate: every reading from Layer 1 is decrypted, parsed,
authenticated, transformed and persisted before anything else sees it.

## Operator chain

| # | Operator | Implementation | Failure codes |
|---|---|---|---|
| 1 | `DecryptJwe` (prod only) | `jobs/sensor_validation/operators/jwe.py` → `VaultJweKeyRing.decrypt_from_peer(value, peer="twin")` | `E150_NOT_JWE`, `E151_JWE_DECRYPT_FAILED` |
| 2 | `ParseJson` | `operators/parse.py` — requires a dict with a string `device_id` | `E100_DESERIALIZE`, `E101_MISSING_DEVICE_ID` |
| 3 | `VerifySignature` | `operators/signature.py` → `auth/verifier.py::Ed25519SignatureVerifier.verify()` | `E200_BAD_SIGNATURE`, `E201_UNKNOWN_DEVICE` |
| 4 | `EnrichAndTransform("twin_v1")` | `operators/transform.py` → `TransformerFactory` → `data_transformer/transformer/twin_v1.py::TwinToGuardian.transform()` | `E3xx` schema, `E4xx` validation |
| 5 | `PersistProcessedReadings` | `operators/persist.py` → `SupabaseProcessedSink.persist_processed_readings()` | `E503_SUPABASE_SINK` |
| 6 | `EncryptJwe` (prod) | re-encrypts for peer `guardian` (default `JWE_OUTPUT_PEER`) | — |

Steps 1–5 each have a `REJECTED` side output routed to `telemetry-dlq`; the main output goes to
`telemetry-validated` as `Sensor.model_dump_json()`, keyed by `sensor_id`.

## Notes on behaviour

- Signature verification strips the `sig` field before validation. Key providers are
  `VaultFileKeyProvider`, `DeviceKeyProvider` (Twin MCP `get_device_key`), `CompositeKeyProvider`
  and `MultiKeyProvider`, selected by `KEY_SOURCE` (`vault | mcp | vault_then_mcp`, default `mcp`).
  Each candidate key is tried twice (`refresh=False`, then `True`) to tolerate rotation.
- A Twin MCP outage during verification is deliberately **not** caught: Flink restarts from its
  checkpoint, so no unverified reading slips through.
- `Sensor.model_validate()` invokes `utils/sensor_verification.py::SensorValidator`; a failure is
  a schema/validation DLQ error.
- `PersistProcessedReadings` shards by `shard_for_sensor_json()` (CRC32) and writes in batches;
  uniqueness on `reading_id` makes replay harmless.
- In production the whole ingest payload is a compact JWE and the validated output is re-encrypted
  for the Guardian's own key so downstream jobs decrypt with peer `guardian`.
- Parallelism 6, checkpointing every 30 s.

## Configuration

| Variable | Meaning |
|---|---|
| `KAFKA_INPUT_TOPIC` | default `telemetry-ingest` |
| `KAFKA_VALIDATED_TOPIC`, `KAFKA_DLQ_TOPIC` | sinks |
| `KEY_SOURCE` | signature key provider |
| `ENVIRONMENT`, `JWE_DECRYPT`, `JWE_ENCRYPT_OUTPUT`, `JWE_ENC` | prod crypto gates |
| `VAULT_SECRETS_DIR` | rendered key location |
| `MCP_URL` | Twin MCP endpoint for key lookup |

## Related

[Data flow](../../overview/data-flow.md) · [Security](../../overview/security.md) ·
[Static check](static-check.md) ·
[original `model-inference-job.md` context](../../model-inference-job.md)
