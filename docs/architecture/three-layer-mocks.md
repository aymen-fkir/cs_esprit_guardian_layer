# Three-layer mocks

`mocks/` contains a deterministic, closed-loop implementation of Layers 1 and 2 used for
integration and adversarial testing. It is not a production Twin or Brain.

## Layer 1 — Digital Twin

| File | Role |
|---|---|
| `mocks/twin/twin_service.py` | `MockTwinService` — device inventory/status, scenario batch generators, `send_telemetry_to_broker()`, `on_telemetry_confirmation()` |
| `mocks/twin/city_simulation.py` | `MockCitySimulator` — 42 devices across 7×6 zones, simple physics and attack effects; deterministic per-device Ed25519 keys derived from `sha256("guardian-mock-twin:<seed>:<did>")` |
| `mocks/twin/mcp_server.py` | FastMCP server over mTLS at `https://<host>:8740/mcp`; query, actuation and containment tools ([list](../reference/mcp-tools.md)) |

Telemetry is published to `telemetry-ingest` with key `sensor_id`. In production mode the payload
is encrypted with a `VaultJweKeyRing` owned by `twin`.

## Layer 2 — City Brain

`mocks/brain/brain_service.py::MockBrainService`:

- `consume_telemetry()` buffers readings with status `WAITING_FOR_GUARDIAN_TRUST`;
- `on_trust_message()` verifies the signed verdict and either executes an `OperationalDecision`
  (`TRUSTED`) or creates an `IncidentReport` with defensive actuation (`UNTRUSTED`), choosing
  behaviour from `zone_id` / `device_type` queried from the Twin and the primary `reasons[0]`;
- `handle_anomaly()` is the legacy direct path.

The holding state is the NIST SP 800-207 guarantee: unverified readings cannot trigger city
actuation.

## Scenarios

`mocks/scenarios/scenario_definitions.py` defines a `Scenario` dataclass and `ALL_SCENARIOS`
with **six** scenarios, each carrying `expected_anomaly`, `expected_twin_status`,
`expected_brain_status` and a `batch_generator`:

| # | Scenario | Expected verdict |
|---|---|---|
| S1 | nominal stream | `TRUSTED` → normal optimisation |
| S2 | `out_of_range` | quarantine, flood-valve relief |
| S3 | `sensor_is_down` (>60 s silence) | quarantine, maintenance dispatch |
| S4 | `spoofed_data` | isolate, security containment |
| S5 | `sensor_malfunction` (jitter burst) | quarantine, technician dispatch |
| S6 | `not_sensor_data` (fabricated signal) | isolate |

> [!NOTE]
> The root README and the kept `TRIPLET_TESTBOOK.md` describe eight scenarios, including a 24 h
> lookback and an anti-corruption ACL gate. Those two are not present in the current
> `scenario_definitions.py`, and the `mocks/run_scenarios.py` harness referenced by the README is
> absent. The code-aligned set is in [Integration scenarios](../testing/integration-scenarios.md).

## Other generators

`mocks/telemetry_generator.py` and `mocks/data_generator/telemetry_generator.py` are older
generators retained for fixture use; they are not part of the current scenario harness.

## Related

[Action taker](action-taker.md) · [MCP tools](../reference/mcp-tools.md) ·
[Integration scenarios](../testing/integration-scenarios.md)
