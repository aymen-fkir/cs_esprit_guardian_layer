import asyncio
import os
import ssl
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastmcp import Client
from fastmcp.client.transports.http import StreamableHttpTransport
from fastmcp.client.transports.sse import SSETransport

from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.logger import get_logger

logger = get_logger(module_name=__name__)

DEFAULT_MCP_URL = "https://host.docker.internal:8740/mcp"


class McpError(RuntimeError):
    """MCP server unreachable, timed out, or the tool returned an error."""


def build_mtls_context(
    *,
    ca_cert: str | Path | None = None,
    client_cert: str | Path | None = None,
    client_key: str | Path | None = None,
    tls_min_version: str = "1.3",
    check_hostname: bool = True,
) -> ssl.SSLContext | None:
    """Build a TLS client context for mTLS against the Twin's HTTPS MCP gateway.

    Returns ``None`` when no TLS/mTLS files are configured.
    """
    if ca_cert is None and client_cert is None and client_key is None:
        return None
    if bool(client_cert) != bool(client_key):
        raise ValueError("Both client_cert and client_key must be provided for mTLS")

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = (
        ssl.TLSVersion.TLSv1_2
        if str(tls_min_version).strip() in ("1.2", "TLSv1.2")
        else ssl.TLSVersion.TLSv1_3
    )
    context.check_hostname = check_hostname
    context.verify_mode = ssl.CERT_REQUIRED

    if ca_cert is not None:
        context.load_verify_locations(cafile=str(ca_cert))
    else:
        context.load_default_certs()

    if client_cert is not None and client_key is not None:
        context.load_cert_chain(certfile=str(client_cert), keyfile=str(client_key))

    return context


def _first_existing(*candidates: Path) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def resolve_mcp_mtls_from_env() -> dict[str, Any]:
    """Resolve mTLS paths and TLS flags from env, Docker secrets, or Vault Agent."""
    is_prod = os.environ.get("ENVIRONMENT", "dev").strip().lower() == "prod"
    vault_dir = Path(
        os.environ.get("VAULT_SECRETS_DIR", "/vault/secrets").strip()
        or "/vault/secrets"
    )
    root = None if is_prod else find_project_root()

    def _resolve(
        env_name: str,
        vault_path: Path,
        docker_secret: Path,
        local_name: str,
    ) -> Path | None:
        override = os.environ.get(env_name, "").strip()
        if override:
            return Path(override)
        if is_prod:
            return vault_path if vault_path.is_file() else None
        candidates: list[Path] = [docker_secret, vault_path]
        if root is not None:
            candidates.extend(
                [
                    root / "secrets" / "dev" / local_name,
                    root / "secrets" / local_name,
                ]
            )
        return _first_existing(*candidates)

    ca_cert = _resolve(
        "MCP_CA_CERT",
        vault_dir / "mcp" / "ca.crt",
        Path("/run/secrets/triplet_ca_cert"),
        "triplet-ca.cert.pem",
    )
    client_cert = _resolve(
        "MCP_CLIENT_CERT",
        vault_dir / "mcp" / "guardian" / "guardian.cert.pem",
        Path("/run/secrets/guardian_mcp_cert"),
        "guardian.cert.pem",
    )
    client_key = _resolve(
        "MCP_CLIENT_KEY",
        vault_dir / "mcp" / "guardian" / "guardian.key.pem",
        Path("/run/secrets/guardian_mcp_key"),
        "guardian.key.pem",
    )

    tls_min_version = os.environ.get("MCP_TLS_MIN_VERSION", "1.3").strip() or "1.3"
    hostname_raw = os.environ.get("MCP_CHECK_HOSTNAME", "true").strip().lower()
    check_hostname = hostname_raw in ("1", "true", "yes", "on")

    return {
        "ca_cert": ca_cert,
        "client_cert": client_cert,
        "client_key": client_key,
        "tls_min_version": tls_min_version,
        "check_hostname": check_hostname,
    }


class McpToolClient:
    """Blocking facade: one background event loop, one short session per call."""

    def __init__(
        self,
        url: str,
        timeout_s: float = 3.0,
        *,
        ca_cert: str | Path | None = None,
        client_cert: str | Path | None = None,
        client_key: str | Path | None = None,
        tls_min_version: str = "1.3",
        check_hostname: bool = True,
    ):
        self._url = url
        self._timeout = timeout_s
        self._is_https = urlsplit(url).scheme.lower() == "https"
        self._ssl_context = (
            build_mtls_context(
                ca_cert=ca_cert,
                client_cert=client_cert,
                client_key=client_key,
                tls_min_version=tls_min_version,
                check_hostname=check_hostname,
            )
            if self._is_https
            else None
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, daemon=True, name="mcp-client"
        )
        self._thread.start()

    def _build_transport(self) -> Any:
        if self._ssl_context is None:
            return self._url
        path = urlsplit(self._url).path.rstrip("/")
        if path.endswith("/sse"):
            return SSETransport(self._url, verify=self._ssl_context)
        return StreamableHttpTransport(self._url, verify=self._ssl_context)

    async def _call(self, name: str, args: dict[str, Any]) -> Any:
        async with Client(self._build_transport(), timeout=self._timeout) as client:
            result = await asyncio.wait_for(client.call_tool(name, args), self._timeout)
            return result.data

    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        fut = asyncio.run_coroutine_threadsafe(self._call(name, args), self._loop)
        try:
            return fut.result(self._timeout * 2)
        except Exception as e:  # noqa: BLE001
            fut.cancel()
            raise McpError(f"call to '{name}' failed: {e!r}") from e

    def get_device_key(self, device_id: str) -> str | None:
        value = self.call_tool("get_device_key", {"device_id": device_id})
        if not isinstance(value, (str, type(None))):
            value = getattr(value, "result", value)
        if value is None or str(value).strip() in ("", "null", "None"):
            return None
        return str(value).strip()

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)


def mcp_client_from_env(
    url: str | None = None,
    *,
    timeout_s: float = 15.0,
) -> McpToolClient:
    """Create an ``McpToolClient`` using ``MCP_URL`` and mTLS env/secret defaults."""
    resolved_url = (
        url.strip()
        if url and url.strip()
        else os.environ.get("MCP_URL", DEFAULT_MCP_URL).strip() or DEFAULT_MCP_URL
    )
    mtls = (
        resolve_mcp_mtls_from_env()
        if urlsplit(resolved_url).scheme.lower() == "https"
        else {}
    )
    return McpToolClient(url=resolved_url, timeout_s=timeout_s, **mtls)
