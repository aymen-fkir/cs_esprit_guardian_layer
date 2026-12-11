"""MCP (Model Context Protocol) Server for Twin Layer Command Interface.

Assigned to: Agent_MCP
Exposes synchronous RPC tools for Layer 2 (City Brain) and Layer 3 (Guardian).
Does NOT route over Kafka. Strictly isolated from Ground Truth SQLite database.
"""

from __future__ import annotations

import inspect
import logging
import os
import ssl
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

try:
    from twin.city_simulation import MockCitySimulator as CitySimulator
except ImportError:
    from city_simulation import MockCitySimulator as CitySimulator

logger = logging.getLogger("twin.mcp_server")

# Global singleton simulator reference for the MCP runtime
_ACTIVE_SIMULATOR: CitySimulator | None = None


def get_active_simulator() -> CitySimulator:
    """Get active simulator instance or initialize default."""
    global _ACTIVE_SIMULATOR
    if _ACTIVE_SIMULATOR is None:
        seed = int(os.getenv("TWIN_SEED", "42"))
        _ACTIVE_SIMULATOR = CitySimulator(seed=seed)
    return _ACTIVE_SIMULATOR


def set_active_simulator(sim: CitySimulator) -> None:
    """Set active simulator instance for testing or runtime binding."""
    global _ACTIVE_SIMULATOR
    _ACTIVE_SIMULATOR = sim


# MCPServer Instance
mcp = MCPServer("TwinLayerCommandServer")


# ============================================================================
# 1. QUERIES (Layer 2 - Brain & Layer 3 - Guardian)
# ============================================================================


@mcp.tool()
def list_devices(zone_id: str | None = None) -> list[dict[str, Any]]:
    """Return inventory and physical ranges (upper/lower bounds) of registered devices.

    Args:
        zone_id: Optional filter by zone_id (e.g., 'zone-1' to 'zone-6').
    """
    sim = get_active_simulator()
    devices = sim.list_devices_spec()
    if zone_id:
        devices = [d for d in devices if d["zone_id"] == zone_id]
    return devices


@mcp.tool()
def get_device_key(device_id: str) -> str | None:
    """Return the Ed25519 public key (base64) for a given device_id.

    Used by Guardian (Layer 3) to verify cryptographic
    signatures of Kafka sensor readings.
    """
    sim = get_active_simulator()
    return sim.get_device_public_key(device_id)


@mcp.tool()
def get_device_state(device_id: str) -> dict[str, Any] | None:
    """Fetch current telemetry and operational state for a specific device.

    Args:
        device_id: The identifier of the device.
    """
    sim = get_active_simulator()
    return sim.get_device_state(device_id)


@mcp.tool()
def get_city_state() -> dict[str, Any]:
    """Fetch high-level overview of city state across
    all 6 zones and active dispatches."""
    sim = get_active_simulator()
    return sim.get_city_state()


@mcp.tool()
def get_reading(reading_id: str) -> dict[str, Any] | None:
    """Fetch past published reading using its reading_id from the broadcast cache."""
    sim = get_active_simulator()
    return sim.get_cached_reading(reading_id)


@mcp.tool()
def get_readings(
    device_id: str | None = None,
    since_ts: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Fetch list of recent published readings from the broadcast cache.

    Args:
        device_id: Optional filter by device ID.
        since_ts: Optional RFC 3339 UTC timestamp to fetch
        readings occurring at or after this time.
        limit: Maximum number of readings to return (default: 50).
    """
    sim = get_active_simulator()
    readings = list(sim.recent_readings_buffer.values())
    if device_id:
        readings = [r for r in readings if r.get("device_id") == device_id]
    if since_ts:
        readings = [r for r in readings if r.get("ts", "") >= since_ts]
    return readings[-limit:]


# ============================================================================
# 2. ACTUATION (Called by Layer 2 - City Brain)
# ============================================================================


@mcp.tool()
def dispatch(
    incident_type: str, zone_id: str, idempotency_key: str | None = None
) -> dict[str, Any]:
    """Dispatch emergency response units to an incident in a specific zone.

    Reduces emergency call volume and resolves incidents in the target zone.
    """
    sim = get_active_simulator()
    return sim.handle_dispatch(
        incident_type=incident_type, zone_id=zone_id, idempotency_key=idempotency_key
    )


@mcp.tool()
def set_signal_plan(
    device_id: str, target_state: str, idempotency_key: str | None = None
) -> dict[str, Any]:
    """Update traffic signal timing plan
    (e.g., 'green_wave', 'normal', 'red_restriction').

    Directly influences vehicle throughput and congestion in the next physics tick.
    """
    sim = get_active_simulator()
    return sim.handle_set_signal_plan(
        device_id=device_id, target_state=target_state, idempotency_key=idempotency_key
    )


@mcp.tool()
def set_valve(
    device_id: str, target_state: str, idempotency_key: str | None = None
) -> dict[str, Any]:
    """Actuate drainage or flood-control water valve (e.g., 'open', 'closed', '50%').

    Directly changes water level discharge dynamics in the next physics tick.
    """
    sim = get_active_simulator()
    return sim.handle_set_valve(
        device_id=device_id, target_state=target_state, idempotency_key=idempotency_key
    )


@mcp.tool()
def switch_grid(
    device_id: str, target_state: str, idempotency_key: str | None = None
) -> dict[str, Any]:
    """Switch power grid substation feeder or load shedding state
    (e.g., 'grid_a', 'grid_b', 'shed', 'standby').

    Directly modulates electrical power load consumption in the next physics tick.
    """
    sim = get_active_simulator()
    return sim.handle_switch_grid(
        device_id=device_id, target_state=target_state, idempotency_key=idempotency_key
    )


@mcp.tool()
def get_command_result(idempotency_key: str) -> dict[str, Any] | None:
    """Retrieve execution result of an actuation command by its idempotency key."""
    sim = get_active_simulator()
    return sim.get_command_result(idempotency_key)


# ============================================================================
# 3. CONTAINMENT (Called by Layer 3 - Guardian)
# ============================================================================


@mcp.tool()
def isolate_device(device_id: str) -> dict[str, Any]:
    """Isolate a suspect device from physical actuation and
    mark its telemetry status as 'isolated'."""
    sim = get_active_simulator()
    return sim.update_device_status(device_id=device_id, new_status="isolated")


@mcp.tool()
def quarantine_device(device_id: str) -> dict[str, Any]:
    """Quarantine an anomalous or compromised device, updating its status
    to 'quarantined' in the stream."""
    sim = get_active_simulator()
    return sim.update_device_status(device_id=device_id, new_status="quarantined")


@mcp.tool()
def reinstate_device(device_id: str) -> dict[str, Any]:
    """Reinstate an isolated or quarantined device back to operational status 'ok'."""
    sim = get_active_simulator()
    return sim.update_device_status(device_id=device_id, new_status="ok")


@mcp.tool()
def release_device(device_id: str) -> dict[str, Any]:
    """Release a device from containment back to operational status 'ok'."""
    sim = get_active_simulator()
    return sim.update_device_status(device_id=device_id, new_status="ok")


@mcp.tool()
def rollback_reading(reading_id: str) -> dict[str, Any]:
    """Flag a falsified or spoofed reading in the stream history as 'rolled_back'."""
    sim = get_active_simulator()
    return sim.rollback_reading(reading_id=reading_id)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _first_existing(*candidates: Path) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def resolve_tls_paths() -> tuple[Path | None, Path | None, Path | None]:
    """Resolve (cert, key, ca) from env, Docker secrets, secrets/dev/, or secrets/."""
    repo_secrets = Path(__file__).resolve().parents[2] / "secrets"

    def _pick(env_name: str, docker_name: str, local_name: str) -> Path | None:
        override = os.getenv(env_name, "").strip()
        if override:
            return Path(override)
        return _first_existing(
            Path("/run/secrets") / docker_name,
            repo_secrets / "dev" / local_name,
            repo_secrets / local_name,
        )

    return (
        _pick("MCP_TLS_CERT", "twin_mcp_cert", "city-twin.cert.pem"),
        _pick("MCP_TLS_KEY", "twin_mcp_key", "city-twin.key.pem"),
        _pick("MCP_TLS_CA", "triplet_ca_cert", "triplet-ca.cert.pem"),
    )


def build_server_ssl_kwargs(
    *,
    certfile: str | Path | None,
    keyfile: str | Path | None,
    ca_certs: str | Path | None,
    require_client_cert: bool = True,
    tls_min_version: str = "1.3",
) -> dict[str, Any]:
    """Build uvicorn SSL/mTLS keyword arguments matching the real Twin (:8740/mcp)."""
    import uvicorn

    if not certfile or not keyfile:
        raise ValueError(
            "MCP TLS requires both server cert (city-twin.cert.pem) and "
            "server key (city-twin.key.pem)"
        )
    cert_path, key_path = Path(certfile), Path(keyfile)
    for label, path in (("server cert", cert_path), ("server key", key_path)):
        if not path.is_file():
            raise FileNotFoundError(f"Mock Twin MCP {label} not found: {path}")

    if require_client_cert:
        if not ca_certs:
            raise ValueError(
                "MCP mutual TLS requires CA cert (triplet-ca.cert.pem) via MCP_TLS_CA"
            )
        ca_path = Path(ca_certs)
        if not ca_path.is_file():
            raise FileNotFoundError(f"Mock Twin MCP CA cert not found: {ca_path}")
    else:
        ca_path = Path(ca_certs) if ca_certs else None

    min_ver = (
        ssl.TLSVersion.TLSv1_2
        if str(tls_min_version).strip() in ("1.2", "TLSv1.2")
        else ssl.TLSVersion.TLSv1_3
    )

    kwargs: dict[str, Any] = {
        "ssl_certfile": str(cert_path),
        "ssl_keyfile": str(key_path),
        "ssl_cert_reqs": (
            int(ssl.CERT_REQUIRED) if require_client_cert else int(ssl.CERT_NONE)
        ),
    }
    if ca_path is not None:
        kwargs["ssl_ca_certs"] = str(ca_path)

    if "ssl_context_factory" in inspect.signature(uvicorn.Config.__init__).parameters:

        def _make_ctx(_config: Any, default_factory: Any) -> ssl.SSLContext:
            ctx = default_factory()
            ctx.minimum_version = min_ver
            return ctx

        kwargs["ssl_context_factory"] = _make_ctx

    return kwargs


def build_app(host: str, transport: str) -> Any:
    mode = transport.strip().lower()
    if mode == "sse":
        return mcp.sse_app(host=host)
    if mode in ("streamable-http", "http", "mcp"):
        return mcp.streamable_http_app(host=host)
    raise ValueError(
        f"Unsupported MCP_TRANSPORT={transport!r}; expected 'streamable-http' or 'sse'"
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("MCP_HOST", "0.0.0.0")
    port = int(os.getenv("MCP_PORT", "8740"))
    transport = os.getenv("MCP_TRANSPORT", "streamable-http")
    tls_enabled = _env_bool("MCP_TLS_ENABLED", default=True)
    require_client_cert = _env_bool("MCP_REQUIRE_CLIENT_CERT", default=True)
    tls_min_version = os.getenv("MCP_TLS_MIN_VERSION", "1.3")

    ssl_kwargs: dict[str, Any] = {}
    if tls_enabled:
        cert_path, key_path, ca_path = resolve_tls_paths()
        ssl_kwargs = build_server_ssl_kwargs(
            certfile=cert_path,
            keyfile=key_path,
            ca_certs=ca_path,
            require_client_cert=require_client_cert,
            tls_min_version=tls_min_version,
        )

    scheme = "https" if tls_enabled else "http"
    endpoint = "/sse" if transport.strip().lower() == "sse" else "/mcp"
    print(
        f"Starting Mock Twin MCP Command Server on {scheme}://{host}:{port}{endpoint} "
        f"(tls={tls_enabled}, mtls={tls_enabled and require_client_cert})..."
    )
    uvicorn.run(build_app(host, transport), host=host, port=port, **ssl_kwargs)
