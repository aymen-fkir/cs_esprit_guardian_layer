import threading
import time
from dataclasses import dataclass
from typing import Any

import pytest

from guardian_layer.consumer_producer.action_taker.exceptions import McpUnavailable
from guardian_layer.consumer_producer.action_taker.mcp_client import ActionExecutor
from guardian_layer.consumer_producer.action_taker.schema import (
    Action,
    OutcomeStatus,
    ToolName,
)
from guardian_layer.mcp_client.client import McpError

DEVICE = "z1-tc1"
OK = {"status": "ok", "device_id": DEVICE}


class FakeClient:
    """Answers each call with the next scripted reply; an exception is raised."""

    def __init__(self, *replies: Any):
        self.replies = list(replies)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        self.calls.append((name, args))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def executor(
    client: FakeClient,
    dry_run: bool = False,
    retry_attempts: int = 3,
    stop_event: threading.Event | None = None,
) -> ActionExecutor:
    return ActionExecutor(
        client,
        retry_attempts=retry_attempts,
        backoff_seconds=0,
        dry_run=dry_run,
        stop_event=stop_event or threading.Event(),
    )


@dataclass
class WrappedReply:
    """What fastmcp's ``result.data`` really is for the twin's tools: the dict is
    wrapped in a generated ``<tool>Output(result=...)`` object."""

    result: Any


ISOLATE = Action(ToolName.ISOLATE_DEVICE, DEVICE)
REINSTATE = Action(ToolName.REINSTATE_DEVICE, DEVICE)


def test_ok_reply_is_done():
    client = FakeClient(OK)
    outcome = executor(client).execute(ISOLATE)
    assert outcome.status is OutcomeStatus.DONE
    assert client.calls == [("isolate_device", {"device_id": DEVICE})]


def test_wrapped_ok_reply_is_done():
    client = FakeClient(WrappedReply(OK))
    assert executor(client).execute(ISOLATE).status is OutcomeStatus.DONE


def test_wrapped_error_reply_is_refused_with_message():
    reply = WrappedReply({"status": "error", "message": "Device rogue-01 not found"})
    outcome = executor(FakeClient(reply)).execute(ISOLATE)
    assert outcome.status is OutcomeStatus.REFUSED
    assert outcome.detail == "Device rogue-01 not found"


def test_reinstate_reads_wrapped_device_state():
    client = FakeClient(
        WrappedReply({"device_id": DEVICE, "status": "quarantined"}), WrappedReply(OK)
    )
    assert executor(client).execute(REINSTATE).status is OutcomeStatus.DONE
    assert len(client.calls) == 2


def test_reinstate_skips_wrapped_unknown_device():
    client = FakeClient(WrappedReply(None))
    assert executor(client).execute(REINSTATE).status is OutcomeStatus.SKIPPED


def test_rollback_passes_reading_id():
    client = FakeClient({"status": "ok", "reading_id": "r-1"})
    executor(client).execute(Action(ToolName.ROLLBACK_READING, "r-1"))
    assert client.calls == [("rollback_reading", {"reading_id": "r-1"})]


def test_error_reply_is_refused_and_not_retried():
    client = FakeClient({"status": "error", "message": "Device z1-tc1 not found"})
    outcome = executor(client).execute(ISOLATE)
    assert outcome.status is OutcomeStatus.REFUSED
    assert "Device z1-tc1 not found" in outcome.detail
    assert len(client.calls) == 1


@pytest.mark.parametrize("reply", ["weird", None])
def test_non_dict_reply_is_refused(reply):
    client = FakeClient(reply)
    outcome = executor(client).execute(ISOLATE)
    assert outcome.status is OutcomeStatus.REFUSED
    assert len(client.calls) == 1


def test_mcp_error_is_retried_then_unavailable():
    client = FakeClient(McpError("down"))
    with pytest.raises(McpUnavailable):
        executor(client, retry_attempts=3).execute(ISOLATE)
    assert len(client.calls) == 3


def test_mcp_error_then_success_is_done():
    client = FakeClient(McpError("blip"), OK)
    outcome = executor(client).execute(ISOLATE)
    assert outcome.status is OutcomeStatus.DONE
    assert len(client.calls) == 2


def test_stop_event_ends_retries():
    stop_event = threading.Event()
    stop_event.set()
    client = FakeClient(McpError("down"))
    with pytest.raises(McpUnavailable):
        executor(client, retry_attempts=5, stop_event=stop_event).execute(ISOLATE)
    assert len(client.calls) == 1


def test_stop_event_cuts_the_backoff_sleep():
    # SIGTERM during a long backoff must not hold shutdown past the grace period
    stop_event = threading.Event()
    client = FakeClient(McpError("down"))
    slow = ActionExecutor(
        client,
        retry_attempts=5,
        backoff_seconds=30,
        dry_run=False,
        stop_event=stop_event,
    )
    threading.Timer(0.2, stop_event.set).start()
    started = time.monotonic()
    with pytest.raises(McpUnavailable):
        slow.execute(ISOLATE)
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("action", [ISOLATE, REINSTATE])
def test_dry_run_makes_no_call(action):
    client = FakeClient(OK)
    outcome = executor(client, dry_run=True).execute(action)
    assert outcome.status is OutcomeStatus.DRY_RUN
    assert client.calls == []


@pytest.mark.parametrize("status", ["isolated", "quarantined"])
def test_reinstate_when_contained(status):
    client = FakeClient({"device_id": DEVICE, "status": status}, OK)
    outcome = executor(client).execute(REINSTATE)
    assert outcome.status is OutcomeStatus.DONE
    assert client.calls == [
        ("get_device_state", {"device_id": DEVICE}),
        ("reinstate_device", {"device_id": DEVICE}),
    ]


@pytest.mark.parametrize("state", [{"device_id": DEVICE, "status": "ok"}, None])
def test_reinstate_skipped_when_ok_or_unknown(state):
    client = FakeClient(state)
    outcome = executor(client).execute(REINSTATE)
    assert outcome.status is OutcomeStatus.SKIPPED
    assert client.calls == [("get_device_state", {"device_id": DEVICE})]


def test_release_device_checks_contained_state():
    release = Action(ToolName.RELEASE_DEVICE, DEVICE)
    client = FakeClient({"device_id": DEVICE, "status": "isolated"}, OK)
    outcome = executor(client).execute(release)
    assert outcome.status is OutcomeStatus.DONE
    assert client.calls == [
        ("get_device_state", {"device_id": DEVICE}),
        ("release_device", {"device_id": DEVICE}),
    ]


# ----------------------------------------------------------------- mTLS Streamable HTTP


def _issue_mtls_bundle(tmp_path):
    """Create a self-signed triplet CA, server cert (127.0.0.1), and guardian cert."""
    import datetime
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now = datetime.datetime.now(datetime.UTC)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "triplet-ca")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    ca_path = tmp_path / "triplet-ca.cert.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))

    def issue(cn: str, *, is_server: bool = False):
        key = ec.generate_private_key(ec.SECP256R1())
        builder = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)]))
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(days=1))
        )
        if is_server:
            builder = builder.add_extension(
                x509.SubjectAlternativeName(
                    [
                        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                        x509.DNSName("localhost"),
                    ]
                ),
                critical=False,
            )
        cert = builder.sign(ca_key, hashes.SHA256())
        cert_path = tmp_path / f"{cn}.cert.pem"
        key_path = tmp_path / f"{cn}.key.pem"
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        key_path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        return cert_path, key_path

    srv_cert, srv_key = issue("city-twin", is_server=True)
    cli_cert, cli_key = issue("guardian", is_server=False)
    return ca_path, srv_cert, srv_key, cli_cert, cli_key


def _start_mtls_mcp_server(ca_path, srv_cert, srv_key):
    """Minimal TLS 1.3 mTLS Streamable HTTP MCP server matching twin's :8740/mcp."""
    import http.server
    import json
    import ssl

    seen_identities: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_DELETE(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            peer_cert = self.connection.getpeercert()  # type: ignore[attr-defined]
            cn = ""
            for field in (peer_cert or {}).get("subject", ()):
                for k, v in field:
                    if k == "commonName":
                        cn = str(v)
            seen_identities.append(cn)
            length = int(self.headers.get("Content-Length") or 0)
            msg = json.loads(self.rfile.read(length).decode("utf-8"))
            method, mid = msg.get("method"), msg.get("id")
            if mid is None:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.send_header("Mcp-Session-Id", "sess-1")
                self.end_headers()
                return
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "city-twin-test", "version": "1.0"},
                }
            elif method == "tools/list":
                device_schema = {
                    "type": "object",
                    "properties": {"device_id": {"type": "string"}},
                    "required": ["device_id"],
                }
                result = {
                    "tools": [
                        {
                            "name": name,
                            "description": name,
                            "inputSchema": device_schema,
                        }
                        for name in (
                            "isolate_device",
                            "quarantine_device",
                            "reinstate_device",
                            "release_device",
                            "get_device_state",
                        )
                    ]
                }
            elif method == "tools/call":
                name = msg["params"]["name"]
                args = msg["params"].get("arguments") or {}
                if name == "get_device_state":
                    body = {"device_id": args["device_id"], "status": "isolated"}
                else:
                    body = {
                        "status": "ok",
                        "device_id": args.get("device_id"),
                        "caller": cn,
                    }
                result = {
                    "content": [{"type": "text", "text": json.dumps(body)}],
                    "structuredContent": body,
                    "isError": False,
                }
            else:
                result = {}
            raw = json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Mcp-Session-Id", "sess-1")
            self.end_headers()
            self.wfile.write(raw)

    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_3
    tls.load_cert_chain(str(srv_cert), str(srv_key))
    tls.load_verify_locations(str(ca_path))
    tls.verify_mode = ssl.CERT_REQUIRED

    class TlsServer(http.server.ThreadingHTTPServer):
        daemon_threads = True

        def get_request(self):
            sock, addr = super().get_request()
            return tls.wrap_socket(sock, server_side=True), addr

        def handle_error(self, request, client_address) -> None:
            return

    httpd = TlsServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, seen_identities


def test_mtls_streamable_http_executes_actions_and_verifies_identity(tmp_path):
    from guardian_layer.mcp_client.client import McpToolClient

    ca_path, srv_cert, srv_key, cli_cert, cli_key = _issue_mtls_bundle(tmp_path)
    httpd, identities = _start_mtls_mcp_server(ca_path, srv_cert, srv_key)
    port = httpd.server_address[1]
    client = McpToolClient(
        f"https://127.0.0.1:{port}/mcp",
        timeout_s=5.0,
        ca_cert=ca_path,
        client_cert=cli_cert,
        client_key=cli_key,
        tls_min_version="1.3",
    )
    try:
        exec_ = ActionExecutor(
            client,
            retry_attempts=1,
            backoff_seconds=0,
            dry_run=False,
            stop_event=threading.Event(),
        )
        outcome = exec_.execute(ISOLATE)
        assert outcome.status is OutcomeStatus.DONE
        assert "guardian" in outcome.detail
        assert exec_.execute(REINSTATE).status is OutcomeStatus.DONE
        assert set(identities) == {"guardian"}
    finally:
        client.close()
        httpd.shutdown()
        httpd.server_close()


def test_mtls_without_client_cert_is_rejected(tmp_path):
    from guardian_layer.mcp_client.client import McpToolClient

    ca_path, srv_cert, srv_key, _, _ = _issue_mtls_bundle(tmp_path)
    httpd, _ = _start_mtls_mcp_server(ca_path, srv_cert, srv_key)
    port = httpd.server_address[1]
    client = McpToolClient(
        f"https://127.0.0.1:{port}/mcp",
        timeout_s=2.0,
        ca_cert=ca_path,
        tls_min_version="1.3",
    )
    try:
        exec_ = ActionExecutor(
            client,
            retry_attempts=1,
            backoff_seconds=0,
            dry_run=False,
            stop_event=threading.Event(),
        )
        with pytest.raises(McpUnavailable):
            exec_.execute(ISOLATE)
    finally:
        client.close()
        httpd.shutdown()
        httpd.server_close()


def test_mtls_partial_client_credentials_raise_value_error(tmp_path):
    from guardian_layer.mcp_client.client import build_mtls_context

    with pytest.raises(ValueError, match="client_cert and client_key"):
        build_mtls_context(client_cert=tmp_path / "guardian.cert.pem")


def test_plain_http_url_skips_mtls_cert_loading(tmp_path):
    from guardian_layer.mcp_client.client import McpToolClient

    # Missing cert paths must not crash when using a plain http:// URL (dev/mock)
    client = McpToolClient(
        "http://127.0.0.1:8002/sse",
        ca_cert=tmp_path / "missing-ca.pem",
        client_cert=tmp_path / "missing-cert.pem",
        client_key=tmp_path / "missing-key.pem",
    )
    try:
        assert client._ssl_context is None
    finally:
        client.close()


def test_mock_twin_mcp_server_enforces_mtls(tmp_path):
    import importlib
    import socket
    import sys

    import uvicorn

    from guardian_layer.mcp_client.client import McpToolClient
    from guardian_layer.utils.helpers import find_project_root

    root = find_project_root()
    assert root is not None
    twin_dir = str(root / "mocks" / "twin")
    if twin_dir not in sys.path:
        sys.path.insert(0, twin_dir)
    mock_mcp = importlib.import_module("mcp_server")

    ca_path, srv_cert, srv_key, cli_cert, cli_key = _issue_mtls_bundle(tmp_path)
    ssl_kwargs = mock_mcp.build_server_ssl_kwargs(
        certfile=srv_cert,
        keyfile=srv_key,
        ca_certs=ca_path,
        require_client_cert=True,
        tls_min_version="1.3",
    )

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    config = uvicorn.Config(
        mock_mcp.build_app("127.0.0.1", "streamable-http"),
        host="127.0.0.1",
        port=port,
        log_level="error",
        **ssl_kwargs,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "mock twin MCP server did not start"

    url = f"https://127.0.0.1:{port}/mcp"
    good_client = McpToolClient(
        url,
        timeout_s=5.0,
        ca_cert=ca_path,
        client_cert=cli_cert,
        client_key=cli_key,
        tls_min_version="1.3",
    )
    bad_client = McpToolClient(
        url,
        timeout_s=2.0,
        ca_cert=ca_path,
        tls_min_version="1.3",
    )
    try:
        good_exec = ActionExecutor(
            good_client,
            retry_attempts=1,
            backoff_seconds=0,
            dry_run=False,
            stop_event=threading.Event(),
        )
        assert good_exec.execute(ISOLATE).status is OutcomeStatus.DONE
        assert good_exec.execute(REINSTATE).status is OutcomeStatus.DONE

        bad_exec = ActionExecutor(
            bad_client,
            retry_attempts=1,
            backoff_seconds=0,
            dry_run=False,
            stop_event=threading.Event(),
        )
        with pytest.raises(McpUnavailable):
            bad_exec.execute(ISOLATE)
    finally:
        good_client.close()
        bad_client.close()
        server.should_exit = True
        thread.join(timeout=5.0)
