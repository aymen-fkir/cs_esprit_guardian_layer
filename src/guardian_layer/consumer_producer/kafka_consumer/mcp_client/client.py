"""Backward-compatible re-export of the shared mTLS ``McpToolClient``."""

from guardian_layer.mcp_client.client import (
    McpError,
    McpToolClient,
    build_mtls_context,
    mcp_client_from_env,
    resolve_mcp_mtls_from_env,
)

__all__ = [
    "McpError",
    "McpToolClient",
    "build_mtls_context",
    "mcp_client_from_env",
    "resolve_mcp_mtls_from_env",
]
