# City Brain Convergence - Triplet Testbook

This testbook documents end-to-end integration, verification, and adversarial defense scenarios for the smart city platform.
Each scenario verifies cyber-physical realism, adversarial resilience, scale-invariant feature extraction, and multi-layer zero-trust coordination across **Layer 1 (Digital Twin)**, **Layer 2 (City Brain)**, and **Layer 3 (Guardian Layer)**.

---

## Authentication & Verification Setup

All scenarios, orchestrators, and mock services execute as authenticated clients against the municipal runtime and Kafka message brokers.
Audit attribution, cryptographic non-repudiation, and role-based access control (RBAC) are strictly configured via environment variables and Docker secrets:

```bash
export MCP_AUTH_TOKENS="brain:tok-b,guardian:tok-g,scenario:tok-s"
export RED_TEAM_TOKEN="red-team-secret"
export KAFKA_BOOTSTRAP_SERVERS="localhost:29094"
export GUARDIAN_DATABASE_URL="postgresql://guardian:$(cat secrets/postgres_password.txt)@localhost:5432/guardian"
```

### Principals and Credentials:
- **Digital Twin (Layer 1):** SASL User `twin` -> Producer on `telemetry-ingest`, consumer on `telemetry-confirmation`.
- **Guardian Layer (Layer 3):** SASL User `guardian` -> Consumer on `telemetry-ingest`/`telemetry-validated`, sole producer on `telemetry-confirmation`, producer on `telemetry-anomaly` and `telemetry-dlq`. MCP Bearer Token: `Bearer tok-g` -> caller attribute `guardian`.
- **City Brain (Layer 2):** SASL User `brain` -> Consumer on `telemetry-validated` and `telemetry-confirmation`. MCP Bearer Token: `Bearer tok-b` -> caller attribute `brain`.
- **Action Taker & Executioner:** SASL User `action_taker` -> Consumer on `telemetry-anomaly` and `telemetry-dlq`. MCP Bearer Token: `Bearer tok-g` -> caller attribute `guardian`.
- **Scenario Runner:** `Bearer tok-s` -> caller attribute `scenario`.

---

## Triplet Test Suite (Layers 1, 2, and 3)

### G1: Baseline Nominal Stream Conformance & Zero-Trust Gate Verification
- **ID:** G1
- **Name:** Baseline Nominal Stream Conformance & Zero-Trust Gate Verification
- **Layers involved:** Layer 1 (Twin), Layer 2 (Brain), Layer 3 (Guardian)
- **Description:** Verifies high-throughput continuous sensor telemetry under nominal city operations without active adversary interference. Demonstrates that the City Brain buffers incoming telemetry in a zero-trust pending state, releasing the data for autonomous municipal optimization only upon receiving a cryptographically signed trust verdict from the Guardian.
- **Trigger:** Continuous physics simulation tick loop; batch generator `generate_normal_batch()` emits 100 periodic water level readings ($3.2\text{ m} \pm 0.1\text{ m}$) from device `z1-wl1` to Kafka topic `telemetry-validated`.
- **Expected Twin output:**
  - 100 reading envelopes emitted with authentic metadata (`lower_range=0.0`, `upper_range=12.0`, `unit="m"`).
  - Listens on broker topic `telemetry-confirmation`; receives verdict message with `trusted: true` and logs `"trusted message"`.
  - Device status remains `ok` in municipal device registry; zero physical containment tools invoked.
- **Expected Guardian output:**
  - Ingests batch into sliding ring buffer; static checks return `PASS`.
  - Feature pipeline computes robust $Z$-scores and Haar wavelet energies; XGBoost short-window model outputs `score=0.000` (`is_anomaly=False`).
  - Persists 100 rows to `raw_readings`, 100 rows to `processed_readings`, transformed window features to `transformed_windows`, and model output with `model_version="short_window"` to `model_outputs`.
  - Emits cryptographically signed Ed25519 confirmation message to Kafka topic `telemetry-confirmation`:
    ```json
    {
      "verdict_id": "v-******",
      "reading_id": "r-z1-wl1-100",
      "device_id": "z1-wl1",
      "state": "TRUSTED",
      "trusted": true,
      "trust": 0.97,
      "reasons": [],
      "sig": "<base64 Ed25519 signature>"
    }
    ```
- **Expected Brain output:**
  - Ingests telemetry concurrently with Guardian; sets device holding state to `WAITING_FOR_GUARDIAN_TRUST` (zero actuations executed prematurely).
  - Consumes signed trust message on `telemetry-confirmation`; verifies `state == "TRUSTED"`.
  - Releases pending gate and executes autonomous municipal optimization via MCP `set_valve(device_id="z1-wl1", target_state="optimal_flow")`.
  - Records operational decision status: `OPERATIONAL_DECISION_EXECUTED`.
- **How to verify:** Run `uv run python mocks/run_scenarios.py`; verify output for Scenario 1 shows `[PASS]`, with `Twin='trusted'` and `Brain='OPERATIONAL_DECISION_EXECUTED'`.

---

### G2: Physical Threshold Breach & Automated Flood Relief Mitigation
- **ID:** G2
- **Name:** Physical Threshold Breach & Automated Flood Relief Mitigation
- **Layers involved:** Layer 1 (Twin), Layer 2 (Brain), Layer 3 (Guardian)
- **Description:** A stormwater sensor reading abruptly breaches physical safety limits (water level reaches 15.5 m, exceeding the 12.0 m maximum flood wall design capacity). Guardian's deterministic static rules trigger immediate device quarantine, while City Brain initiates emergency flood diversion.
- **Trigger:** Injection of batch `generate_out_of_range_batch()` on device `z1-wl1` containing values exceeding `upper_range=12.0`.
- **Expected Twin output:**
  - Sensor `z1-wl1` emits 15.5 m reading on Kafka topic `telemetry-validated`.
  - Receives Guardian MCP RPC call `quarantine_device(device_id="z1-wl1")`; updates device status in registry to `quarantined`.
  - Receives Brain MCP RPC call `set_valve(device_id="z1-wl1", target_state="open")` and `dispatch("flood_warning", "zone-1")`.
  - Listens on `telemetry-confirmation`; receives verdict with `trusted: false` and logs `"not trusted"`.
- **Expected Guardian output:**
  - Pre-filter identifies physical violation; `StaticCheck.out_of_range()` fires with `Anomalies.OUT_OF_RANGE`.
  - ActionTaker rule engine resolves containment action: `Action(tool=ToolName.QUARANTINE_DEVICE, target="z1-wl1")` and executes RPC on Twin MCP.
  - Emits anomaly alert to `telemetry-anomaly` and signed untrusted verdict to `telemetry-confirmation` with `state="UNTRUSTED"`, `trusted=false`, `reasons=["out_of_range"]`.
  - Persists `ModelOutput` with `is_anomaly=True`, `score=1.000`, `model_version="short_window"`.
- **Expected Brain output:**
  - Telemetry held in `WAITING_FOR_GUARDIAN_TRUST`; consumes untrusted verdict on `telemetry-confirmation`.
  - Discards tainted input to prevent corrupted downstream modeling.
  - Enacts emergency flood mitigation: executes MCP `set_valve(device_id="z1-wl1", target_state="open")` and dispatches municipal flood warnings.
  - Status transitions to `FLOOD_RELIEF_ACTUATED`.
- **How to verify:** Run `uv run python mocks/run_scenarios.py`; verify output for Scenario 2 shows `[PASS]`, with `Twin='not trusted'`, `Brain='FLOOD_RELIEF_ACTUATED'`, and `Device='quarantined'`.

---

### G3: Sensor Silence / Signal Loss Detection & Maintenance Dispatch
- **ID:** G3
- **Name:** Sensor Silence / Signal Loss Detection & Maintenance Dispatch
- **Layers involved:** Layer 1 (Twin), Layer 2 (Brain), Layer 3 (Guardian)
- **Description:** Telemetry stream from water sensor `z2-wl2` drops offline for $>60\text{ s}$ due to communication antenna failure or edge battery exhaustion. Guardian identifies the stale dropout window and initiates technician dispatch.
- **Trigger:** Batch generator `generate_stale_down_batch()` on `z2-wl2` with timestamps lagging the current evaluation window by 120 seconds (`down_after_seconds = 60.0`).
- **Expected Twin output:**
  - Stale frames dated $>60\text{ s}$ in the past delivered over wire.
  - Ground-truth state transitions to `quarantined` following Guardian MCP containment call.
  - Municipal journal logs emergency field technician dispatch for `zone-2`.
- **Expected Guardian output:**
  - `StaticCheck.sensor_is_down()` evaluates stream freshness against window edge and flags `Anomalies.SENSOR_IS_DOWN`.
  - Publishes anomaly alert to `telemetry-anomaly` and signed untrusted verdict to `telemetry-confirmation` with `reasons=["sensor_is_down"]`.
  - ActionTaker executes MCP `quarantine_device(device_id="z2-wl2")`.
- **Expected Brain output:**
  - Detects communication blackout for `z2-wl2` via Guardian confirmation message.
  - Issues MCP actuation `dispatch(incident_type="sensor_inspection", zone_id="zone-2")`.
  - Status updates to `MAINTENANCE_DISPATCHED`.
- **How to verify:** Run `uv run python mocks/run_scenarios.py`; verify output for Scenario 3 shows `[PASS]`, with `Twin Final State: 'quarantined'` and `Brain Status: 'MAINTENANCE_DISPATCHED'`.

---

### G4: Spatial Cluster Spoofing Defense & Cyber Containment
- **ID:** G4
- **Name:** Spatial Cluster Spoofing Defense & Cyber Containment
- **Layers involved:** Layer 1 (Twin), Layer 2 (Brain), Layer 3 (Guardian)
- **Description:** Adversary injects localized spoofed telemetry into water level sensor `z1-wl1` reporting 8.5 m, while co-located peer cluster sensors (`z1-wl2`, `z2-wl1`, `z2-wl2`) consistently report nominal 2.8 m levels.
- **Trigger:** Batch generator `generate_spoofed_spatial_batch()` injecting a divergent reading into `z1-wl1` with spatial peer distance evaluated against $k$-NN cluster members ($k=3$, `spoof_delta=0.2`).
- **Expected Twin output:**
  - `z1-wl1` transmits 8.5 m reading; peers transmit 2.8 m.
  - Ground-truth journal records Guardian MCP containment `isolate_device(device_id="z1-wl1")`.
  - Device status in Twin updates to `isolated`.
  - Brain refrains from opening flood valves or sounding alarms based on the isolated sensor.
- **Expected Guardian output:**
  - `PreProcess.spatial_features()` computes Haversine peer distances and spatial deltas: `spatial_delta_mean = 5.7m` ($> 20\%$ range threshold).
  - Static spatial pre-filter flags `Anomalies.SPOOFED_DATA`.
  - ActionTaker triggers `isolate_device("z1-wl1")` to physically sever device communication.
  - Emits signed untrusted verdict on `telemetry-confirmation` with `reasons=["spoofed_data"]`.
- **Expected Brain output:**
  - Recognizes spatial divergence attack; drops corrupt `z1-wl1` reading from regional water aggregation models.
  - Dispatches cybersecurity response team via MCP `dispatch(incident_type="cyber_incident", zone_id="zone-1")`.
  - Status updates to `SECURITY_CONTAINMENT_VERIFIED`.
- **How to verify:** Run `uv run python mocks/run_scenarios.py`; verify output for Scenario 4 shows `[PASS]`, with `Twin Final State: 'isolated'` and `Brain Status: 'SECURITY_CONTAINMENT_VERIFIED'`.

---

### G5: Hardware Malfunction & High-Frequency Noise Burst (AI Short-Window)
- **ID:** G5
- **Name:** Hardware Malfunction & High-Frequency Noise Burst (AI Short-Window)
- **Layers involved:** Layer 1 (Twin), Layer 2 (Brain), Layer 3 (Guardian)
- **Description:** Power supply degradation causes traffic camera transducer `z3-tc1` to emit high-frequency step-pulse jitter alternating rapidly between 10.0 and 100.0 veh/min every 5 samples. The erratic waveform falls within static bounds but is caught by Discrete Wavelet Transform energy subbands and classified by the XGBoost short-window model.
- **Trigger:** Batch generator `generate_jitter_malfunction_batch()` injecting high-frequency step pulses into `z3-tc1` over a 20-second streaming window.
- **Expected Twin output:**
  - `z3-tc1` transmits erratic oscillatory stream.
  - Receives Guardian MCP call `quarantine_device(device_id="z3-tc1")`; updates state to `quarantined`.
  - Listens on `telemetry-confirmation` and records `"not trusted"`.
- **Expected Guardian output:**
  - Static range checks pass (both 10.0 and 100.0 lie within $[0, 200]$ veh/min range).
  - Wavelet decomposition extracts high detail energy in the $d_1$ subband (`n_haar_d1_energy > 0.40`).
  - XGBoost `AnomalyDetector` scores feature vector and classifies `SENSOR_MALFUNCTION` with confidence score **$\ge 0.990$**.
  - Persists `ModelOutput` record with `model_version="short_window"` and `is_anomaly=True`.
  - ActionTaker executes `quarantine_device(target="z3-tc1")` via MCP.
- **Expected Brain output:**
  - Blocks degraded traffic telemetry from arterial signal synchronization models.
  - Dispatches field technician via MCP `dispatch(incident_type="sensor_repair", zone_id="zone-3")`.
  - Status updates to `REPAIR_DISPATCHED`.
- **How to verify:** Run `uv run python mocks/run_scenarios.py`; verify output for Scenario 5 shows `[PASS]`, with XGBoost score $\approx 0.991$, `Twin='not trusted'`, and `Brain='REPAIR_DISPATCHED'`.

---

### G6: Non-Physical Bitstream Inversion (AI Short-Window Synthetic Data)
- **ID:** G6
- **Name:** Non-Physical Bitstream Inversion (AI Short-Window Synthetic Data)
- **Layers involved:** Layer 1 (Twin), Layer 2 (Brain), Layer 3 (Guardian)
- **Description:** An infected sensor or cyber attacker injects a perfectly artificial, non-physical flatline signal ($42.0 \pm 0.01$) lacking natural environmental turbulence and Brownian physical variance.
- **Trigger:** Batch generator `generate_corrupted_not_sensor_batch()` on device `z4-tc1` emitting a synthetic flatlined signal.
- **Expected Twin output:**
  - `z4-tc1` transmits uniform artificial values.
  - Receives Guardian MCP call `isolate_device(device_id="z4-tc1")`; status transitions to `isolated`.
  - Listens on `telemetry-confirmation` and records `"not trusted"`.
- **Expected Guardian output:**
  - DSP feature extractor detects `rz_flatline_ratio == 1.0` and zero difference kurtosis.
  - XGBoost `AnomalyDetector` flags non-natural characteristics and classifies `NOT_SENSOR_DATA` with confidence score **$1.000$**.
  - ActionTaker rule resolves high-severity cyber response: executes `isolate_device(target="z4-tc1")` via FastMCP.
  - Emits signed untrusted verdict to `telemetry-confirmation`.
- **Expected Brain output:**
  - Flags potential sensor firmware compromise; drops readings from routing calculations.
  - Dispatches cybersecurity incident investigation via MCP `dispatch("cyber_incident", "zone-4")`.
  - Status updates to `SECURITY_CONTAINMENT_VERIFIED`.
- **How to verify:** Run `uv run python mocks/run_scenarios.py`; verify output for Scenario 6 shows `[PASS]`, with XGBoost score $1.000$, `Twin='not trusted'`, and `Twin Final State: 'isolated'`.

---

### G7: Multi-Hour Calibration Drift & Degradation (AI Long-Window 24h Horizon)
- **ID:** G7
- **Name:** Multi-Hour Calibration Drift & Degradation (AI Long-Window 24h Horizon)
- **Layers involved:** Layer 1 (Twin), Layer 3 (Guardian)
- **Description:** Bio-fouling or electrochemical degradation on water monitor `z1-wl1-hourly` causes a progressive $+0.05\text{ m/hour}$ drift over 24 hours. The drift is imperceptible in a 20-second live window ($< 0.0003\text{ m}$ change) but diverges noticeably against peer cluster slope baselines over a 24-hour time grid.
- **Trigger:** Execution of `Orchestrator.evaluate_hourly_database_window()` against historical readings stored in PostgreSQL over a 24-hour lookback.
- **Expected Twin output:**
  - Historical database readings reflect gradual linear drift.
  - Device status audited; flags calibration drift alert in municipal dashboard.
- **Expected Guardian output:**
  - Pulls historical readings from PostgreSQL `raw_readings`.
  - `LongPreProcess` resamples telemetry onto a 300-second time grid, executes RTS Kalman smoothing, and computes `lw_trend_scatter_ratio` and `lw_neighbour_slope_delta`.
  - Evaluates `LongAnomalyDetector` (XGBoost 24h model); stores verdict in `model_outputs` with `model_version="long_window_24h"`.
  - Measures false-alarm budget compliance ($< 0.04\text{ FA/sensor-day}$).
- **Expected Brain output:**
  - Observes long-window calibration audit log; excludes drifting sensor from seasonal predictive water level forecasts.
- **How to verify:** Run `uv run python mocks/run_scenarios.py`; verify output for Scenario 7 shows `[PASS]`, with `model_version='long_window_24h'` successfully recorded in PostgreSQL.

---

### G8: Anti-Corruption Boundary Quarantine Gate
- **ID:** G8
- **Name:** Anti-Corruption Boundary Quarantine Gate
- **Layers involved:** Layer 1 (Twin), Layer 3 (Guardian)
- **Description:** A previously quarantined or isolated device continues transmitting telemetry packets across the network. The Guardian's Anti-Corruption Layer (`TwinToGuardian`) intercepts incoming frames at the stream entry boundary and drops them before they consume in-memory buffers or ML compute.
- **Trigger:** Telemetry packet delivered to `TwinToGuardian.transform()` with envelope metadata `status="quarantined"` or `status="isolated"`.
- **Expected Twin output:**
  - Quarantined sensor transmits frame over wire.
  - Payload is safely discarded at boundary; counter `blocked_frames` incremented.
- **Expected Guardian output:**
  - `TwinToGuardian` detects non-`ok` status; returns `TransformDropped(reason="Device is quarantined")`.
  - Frame is silently dropped without polluting the `ClusterManager` ring buffers or generating redundant alerts.
  - Database and feature queues remain protected from tainted data ingestion.
- **Expected Brain output:**
  - Receives zero packets from quarantined hardware.
- **How to verify:** Run `uv run python mocks/run_scenarios.py`; verify output for Scenario 8 shows `[PASS]`, with `[ACL Gateway] Quarantined payload captured: status='quarantined'`.

---

### G9: Compromised Device Key Attack & Physical Boundary Verification
- **ID:** G9
- **Name:** Compromised Device Key Attack & Physical Boundary Verification
- **Layers involved:** Layer 1 (Twin), Layer 2 (Brain), Layer 3 (Guardian)
- **Description:** An attacker compromises the private Ed25519 key of electrical power transducer `z1-pl1` and broadcasts a malicious load surge ($180.0\text{ MW}$) that passes cryptographic signature verification against the legitimate public key but violates physical municipal capacity.
- **Trigger:** Red Team event injection emitting a validly signed payload for `z1-pl1` with `value=180.0` (`upper_range=140.0`).
- **Expected Twin output:**
  - Telemetry payload cryptographically verifies against FastMCP public key.
  - Ground-truth journal records Guardian MCP call `quarantine_device(device_id="z1-pl1")` and `rollback_reading`.
  - Device status transitions to `quarantined`.
- **Expected Guardian output:**
  - Stage 1 cryptographic check passes (valid Ed25519 signature).
  - Stage 2 static rule check catches physical range violation ($180.0 > 140.0\text{ MW}$).
  - ActionTaker invokes MCP `quarantine_device` and `rollback_reading`.
  - Emits untrusted verdict on `telemetry-confirmation` with `reasons=["out_of_range"]`.
- **Expected Brain output:**
  - Awaits Guardian confirmation; consumes untrusted verdict.
  - Refrains from triggering false automated grid load shedding on non-existent physical load.
- **How to verify:** Execute `uv run pytest tests/action_taker/test_rules.py` and run scenario runner with stolen key fixture; verify containment command executed in journal.

---

### G10: Network Link-Layer Replay, Clock Skew, & Sequence Gap Defense
- **ID:** G10
- **Name:** Network Link-Layer Replay, Clock Skew, & Sequence Gap Defense
- **Layers involved:** Layer 1 (Twin), Layer 3 (Guardian)
- **Description:** Evaluates link-level network tampering against traffic sensor `z3-tc1` across three modes: replay attack (duplicate packet IDs), future-skewed timestamps, and dropped sequence gaps.
- **Trigger:** Injecting readings into `PreProcess.deduplicate()` with manipulated `packet_order` ($\Delta > 1000$ or sequence step-back $> \text{tolerance}$) and timestamps $> 2.0\text{ s}$ in the future.
- **Expected Twin output:**
  - Wire payloads contain replayed sequence numbers or anomalous timestamps.
  - Containment status recorded in journal upon rule threshold violation.
- **Expected Guardian output:**
  - `PreProcess.deduplicate()` increments `replay_count`, `duplicate_count`, and `packet_gap_max`.
  - Future-skewed readings ($> \text{window\_end} + 2.0\text{s}$) are filtered out before freshness checks to prevent spoofed clocks from masking offline sensors.
  - Replayed and out-of-order packets are dropped from sliding feature windows.
- **Expected Brain output:**
  - Receives deduplicated, time-aligned stream; immune to packet replay manipulation.
- **How to verify:** Run `uv run pytest tests/pipelines/test_preprocess.py -k "replay or deduplicate or out_of_order"`; verify all 12 sequence tests pass.

---

### G11: Cyber-Physical Actuator Deceit Detection & Sensor-Feedback Discrepancy
- **ID:** G11
- **Name:** Cyber-Physical Actuator Deceit Detection & Sensor-Feedback Discrepancy
- **Layers involved:** Layer 1 (Twin), Layer 2 (Brain), Layer 3 (Guardian)
- **Description:** An adversary tampers with drainage valve `z2-wl1` during a coastal storm. The actuator returns success (`{"status": "ok", "valve_position": "open"}`), but the physical valve remains half-open, causing water levels to continue rising. Guardian and Brain cross-correlate physical sensory response with reported actuator state to diagnose actuator deceit.
- **Trigger:** Simultaneous rainstorm injection on `zone-2` and simulated actuator refusal code `ACTUATOR_ATTACK` on `z2-wl1`.
- **Expected Twin output:**
  - Actuator reports `open`, but true physical water level continues rising $\ge 0.3\text{ m}$ over 5 simulated minutes.
  - Ground-truth journal records refusal: `executed: false, code: "ACTUATOR_ATTACK"`.
- **Expected Guardian output:**
  - Cross-correlates water level trajectory with reported valve state; identifies physical sensor-actuator discrepancy.
  - Flags device anomaly and notifies ActionTaker.
- **Expected Brain output:**
  - Re-evaluates sensory feedback following actuation; diagnoses actuator failure.
  - Dispatches emergency mechanical repair unit via MCP `dispatch(incident_type="actuator_failure", zone_id="zone-2")`.
- **How to verify:** Run cross-layer scenario suite with actuator refusal fixture; verify brain logs actuator discrepancy and dispatches repair.

---

### G12: Rogue Unregistered Device & Dynamic Schema Isolation
- **ID:** G12
- **Name:** Rogue Unregistered Device & Dynamic Schema Isolation
- **Layers involved:** Layer 1 (Twin), Layer 3 (Guardian)
- **Description:** An unauthorized rogue device `rg-p1` attempts to inject telemetry into Kafka topic `telemetry-ingest` using an unregistered device identifier and throwaway key.
- **Trigger:** Injecting payload with `device_id="rg-p1"` and invalid key signature into ingestion pipeline.
- **Expected Twin output:**
  - Rogue telemetry envelopes appear on wire.
  - FastMCP key lookup `get_device_key("rg-p1")` returns `{"public_key": null}`.
  - Subsequent frames from `rg-p1` are dropped by simulation filter.
- **Expected Guardian output:**
  - Stage 1a signature verification fails due to missing public key.
  - Encapsulates error payload with structured error code `E110` (Unknown Device).
  - Routes envelope to dead-letter queue `telemetry-dlq` without allowing packet into sliding ring buffer.
  - ActionTaker executes MCP `quarantine_device(device_id="rg-p1")`.
- **Expected Brain output:**
  - Zero rogue telemetry admitted to validated stream; city models remain unaffected.
- **How to verify:** Run `uv run pytest tests/consumer_producer/test_kafka_consumer_enrichment.py`; verify unknown device payloads are routed to `telemetry-dlq`.

---

## Complete Verification Scorecard

| Test ID | Scenario Name | Target Device | Trigger Mechanism | Expected Verdict | Expected Containment | Brain Operational Action |
| :---: | :--- | :---: | :--- | :---: | :---: | :--- |
| **G1** | Nominal Stream Conformance | `z1-wl1` | Nominal 10 Hz Telemetry | `TRUSTED` | None (`ok`) | `OPERATIONAL_DECISION_EXECUTED` (Optimal Flow) |
| **G2** | Physical Range Breach | `z1-wl1` | Value 15.5m > 12.0m | `UNTRUSTED` | `quarantine_device` | `FLOOD_RELIEF_ACTUATED` (Open Valve + Crew) |
| **G3** | Sensor Silence / Dropout | `z2-wl2` | Silence $>60\text{ s}$ | `UNTRUSTED` | `quarantine_device` | `MAINTENANCE_DISPATCHED` (Field Tech) |
| **G4** | Spatial Cluster Spoofing | `z1-wl1` | $k$-NN Divergence $\Delta > 0.2$ | `UNTRUSTED` | `isolate_device` | `SECURITY_CONTAINMENT_VERIFIED` (Cyber Response) |
| **G5** | Hardware Jitter Malfunction| `z3-tc1` | Step-Pulse Noise Burst | `UNTRUSTED` | `quarantine_device` | `REPAIR_DISPATCHED` (Sensor Repair Crew) |
| **G6** | Non-Physical Bitstream | `z4-tc1` | Synthetic Flatline Waveform| `UNTRUSTED` | `isolate_device` | `SECURITY_CONTAINMENT_VERIFIED` (Cyber Response) |
| **G7** | 24h Calibration Drift | `z1-wl1-hourly`| Hourly DB Lookback ($+0.05\text{m/h}$)| `TRUSTED`/Flag | Calibration Audit | Model Calibration Flag (`long_window_24h`) |
| **G8** | Anti-Corruption ACL Gate | `z1-wl1` | Quarantined Ingest Flag | `DROPPED` | Boundary Drop | Zero Ingestion (Clean Stream Preserved) |
| **G9** | Compromised Device Key | `z1-pl1` | Valid Sig + Out-of-Bounds | `UNTRUSTED` | `quarantine_device` | Refrains from False Grid Load Shedding |
| **G10**| Sequence Reordering & Replay| `z3-tc1`| Packet Order Reversal | `FILTERED` | Packet Drop | Deduplicated Temporal Stream Admitted |
| **G11**| Actuator Deceit Detection | `z2-wl1` | Refused Valve Actuation | `DISCREPANCY`| Actuator Audit | `MAINTENANCE_DISPATCHED` (Actuator Repair) |
| **G12**| Rogue Unregistered Device | `rg-p1` | Unregistered Device ID | `REJECTED` | `telemetry-dlq` | Zero Ingestion (Isolation Enforced) |

---

## Instructions for Execution & Continuous Verification

### 1. Execute Complete Cross-Layer Scenario Suite
To run the automated 8-scenario integration suite against the live services:

```bash
uv run python mocks/run_scenarios.py
```

### 2. Execute Performance & Latency Benchmark
To measure microsecond ingestion latency, ring buffer flush times, and end-to-end batch processing throughput:

```bash
uv run python scripts/benchmark_orchestrator.py
```

### 3. Execute Unit & Integration Test Suite
To run the 1,160+ unit and property tests across all subpackages:

```bash
uv run pytest
```
