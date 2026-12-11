# Integration scenarios

The closed-loop verification suite exercises Layers 1, 3 and 2 together: Twin generates a fault,
Guardian checks/inferences and signs a verdict, Twin receives the verdict, and the Brain either
acts or opens an incident. Scenario definitions live in
`mocks/scenarios/scenario_definitions.py`.

## Scenario contract

Each `Scenario` dataclass carries:

| Field | Meaning |
|---|---|
| `name` / `id` | identifier |
| `expected_anomaly` | label expected on `telemetry-anomaly` (or null) |
| `expected_twin_status` | device status after Guardian's MCP containment call |
| `expected_brain_status` | Brain decision (`OperationalDecision` or `IncidentReport`) |
| `batch_generator` | call into `MockTwinService.generate_*_batch()` |

## Defined scenarios (6)

| # | Name | Fault | Expected Guardian result |
|---|---|---|---|
| S1 | `normal` | nominal stream | no anomaly; `TRUSTED` verdict; Brain runs optimisation (`set_valve("optimal_flow")`, `set_signal_plan("green_wave")`, `switch_grid("balanced")`) |
| S2 | `out_of_range` | value 15.5 m > 12.0 m upper range | `out_of_range`; device quarantined; Brain opens flood relief |
| S3 | `sensor_is_down` | silence > 60 s | `sensor_is_down`; device quarantined; Brain dispatches maintenance |
| S4 | `spoofed_data` | spatial cluster spoofing | `spoofed_data`; device isolated; Brain confirms containment |
| S5 | `sensor_malfunction` | hardware jitter burst | XGBoost `sensor_malfunction` (example score 0.991); technician dispatched |
| S6 | `not_sensor_data` | synthetic bitstream inversion | XGBoost `not_sensor_data` (example score 1.000); device isolated |

## Trust gating asserted in every scenario

1. The Brain's telemetry buffer starts at `WAITING_FOR_GUARDIAN_TRUST`.
2. `MockBrainService.on_trust_message()` verifies the Ed25519 verdict and `sig_hash` before acting.
3. Only `TRUSTED` verdicts produce `OperationalDecision`; `UNTRUSTED` verdicts produce an
   `IncidentReport` with defensive actuation chosen from `zone_id`, `device_type` and
   `reasons[0]`.

## Relationship to older documents

The root README §5, the kept [`TRIPLET_TESTBOOK.md`](../TRIPLET_TESTBOOK.md) and the
[Scenario / Action Matrix](../GUARDIAN_SCENARIO_MATRIX.md) describe a wider narrative set
(G1–G12, including 24 h drift, an anti-corruption ACL gate, replay/clock skew, actuator deceit
and a rogue device) and reference a `mocks/run_scenarios.py` harness. Only G1–G6 are executable in
the current `scenario_definitions.py`, and that harness is absent. This page describes what the
repository actually defines; the older documents are retained for their adversarial-test
narrative.

## Related

[Three-layer mocks](../architecture/three-layer-mocks.md) · [Test suite](test-suite.md) ·
[Expected results](../research/expected-results.md)
