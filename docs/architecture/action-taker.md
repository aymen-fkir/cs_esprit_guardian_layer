# Action Taker

**Entry:** `src/guardian_layer/consumer_producer/action_taker/main.py::main` ·
**Runtime:** standalone `confluent-kafka` consumer (not Flink) ·
**Consumes:** `telemetry-anomaly`, `telemetry-dlq` (group `action-taker-processor`) ·
**Acts through:** Twin MCP containment tools.

The Action Taker converts Guardian decisions into physical containment actions on Layer 1.

## Flow

```text
telemetry-anomaly / telemetry-dlq
        → ActionTaker.run()  (poll)
        → parse()            (optional JWE decrypt, peer guardian)
        → Rules.decide()     (label / error code → action)
        → ActionExecutor.execute()  (MCP tool call to Twin)
        → manual offset commit
```

## Rules

`rules.py::Rules.decide`:

| Signal | Containment action |
|---|---|
| `spoofed_data`, `not_sensor_data` | `isolate_device` + `rollback_reading` (after a `RepeatCounter` threshold) |
| `out_of_range`, `sensor_malfunction`, `sensor_is_down` | `quarantine_device` |
| `label=None` (recovery) | `reinstate_device` |
| DLQ `E2xx` (signature/forgery) | `isolate_device` + `rollback_reading` |
| DLQ `E3xx` / `E4xx` | `quarantine_device` after N hits |

Tools are enumerated in `action_taker/schema.py::ToolName` and documented in
[MCP tools](../reference/mcp-tools.md).

## Delivery semantics

Offsets are committed **manually** after a successful action. If the Twin MCP server is
unreachable, the consumer rewinds to the last committed offset on restart, so an action is never
silently dropped. This is at-least-once behaviour; containment tools are designed to be
idempotent.

## Configuration

`action_taker/utils/settings.py::Settings` uses two sources: `ACTION_TAKER_` prefixed environment
variables, then `action_taker/utils/settings.yaml` (override `ACTION_TAKER_CONFIG`). Nested groups:
`KafkaSettings`, `McpSettings`, `JweSettings`, `RuleSettings`, `dry_run`.

| Variable / key | Meaning |
|---|---|
| `ACTION_TAKER_DRY_RUN` | true in dev — log decisions without acting |
| `KAFKA_BOOTSTRAP`, `MCP_URL` | environment overrides applied in `model_post_init()` |
| `MCP_*_CERT`, `JWE_DECRYPT`, `VAULT_SECRETS_DIR` | mTLS and prod decryption |
| `ACTION_TAKER_CONFIG` | alternate settings YAML (missing file is an error) |

## Related

[Three-layer mocks](three-layer-mocks.md) · [MCP tools](../reference/mcp-tools.md) ·
[Security](../overview/security.md)
