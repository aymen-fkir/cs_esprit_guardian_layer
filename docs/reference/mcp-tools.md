# MCP tools

The Digital Twin exposes a FastMCP server over mTLS at `https://<host>:8740/mcp`
(`mocks/twin/mcp_server.py`). Guardian uses it for both reading state and containment; the mock
City Brain uses it to decide which defensive action to take.

## Tool groups

### Queries

| Tool | Returns |
|---|---|
| `list_devices` | device inventory |
| `get_device_key` | a device's Ed25519 public key (used by signature verification) |
| `get_device_state` | current status, type, zone and location of a device |
| `get_city_state` | aggregate city state |
| `get_reading` | a single reading |
| `get_readings` | multiple readings |

### Actuation (Layer 2 / City Brain)

| Tool | Purpose |
|---|---|
| `set_signal_plan` | change arterial traffic signal plan (e.g. `green_wave`) |
| `set_valve` | set stormwater valve flow (e.g. `optimal_flow`, flood relief) |
| `switch_grid` | change power distribution mode (e.g. `balanced`) |
| `dispatch` | dispatch a maintenance crew |

### Containment (Layer 3 / Guardian)

| Tool | Purpose |
|---|---|
| `isolate_device` | remove a device from service after a spoof / fabricated-signal verdict |
| `quarantine_device` | quarantine a malfunctioning or out-of-range device |
| `reinstate_device` | restore a device when a verdict clears it (`label=None`) |
| `release_device` | release a quarantine after verification |
| `rollback_reading` | undo a corrupted reading |
| `get_device_state` | verify the effect of a containment action |

## Action Taker rule mapping

`consumer_producer/action_taker/rules.py::Rules.decide` maps verdict labels to tools:

| Signal | Action |
|---|---|
| `spoofed_data`, `not_sensor_data` | isolate + rollback (after a `RepeatCounter` threshold) |
| `out_of_range`, `sensor_malfunction`, `sensor_is_down` | quarantine |
| `label=None` | reinstate |
| DLQ `E2xx` | isolate + rollback |
| DLQ `E3xx` / `E4xx` | quarantine after N hits |

`ActionExecutor.execute()` (`action_taker/mcp_client.py`) performs the call. Offsets are committed
manually in `ActionTaker.run()`; if MCP is unreachable, the consumer rewinds rather than losing the
work. The dry-run flag (`ACTION_TAKER_DRY_RUN`, true in dev) logs decisions without acting.

## Transport

- Client: `guardian_layer/mcp_client/client.py::build_mtls_context()` /
  `resolve_mcp_mtls_from_env()` — TLS 1.3, CA/cert/key from `MCP_CA_CERT`, `MCP_CLIENT_CERT`,
  `MCP_CLIENT_KEY` → Vault paths `mcp/ca.crt`, `mcp/guardian/guardian.*` → Docker secrets →
  `secrets/dev/`.
- Server: `mocks/twin/mcp_server.py::build_server_ssl_kwargs()` / `resolve_tls_paths()`.

## Related

[Three-layer mocks](../architecture/three-layer-mocks.md) ·
[Action taker](../architecture/action-taker.md) · [Security](../overview/security.md)
