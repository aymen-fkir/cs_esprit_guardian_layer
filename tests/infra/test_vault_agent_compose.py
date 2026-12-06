"""Tests for the Vault Agent sidecar setup in docker-compose.processing.yml."""

import json
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root


@pytest.fixture(scope="module")
def root() -> Path:
    found = find_project_root()
    assert found is not None
    return found


@pytest.fixture(scope="module")
def processing_compose(root: Path) -> dict[str, Any]:
    raw = (root / "docker-compose.processing.yml").read_text(encoding="utf-8")
    return yaml.safe_load(raw)


def test_vault_agent_service_and_shared_volume(
    root: Path, processing_compose: dict[str, Any]
):
    services = processing_compose["services"]
    assert "vault-agent" in services

    vault_agent = services["vault-agent"]
    assert vault_agent["image"].startswith("hashicorp/vault:")
    assert "vault_keys:/vault/secrets" in vault_agent["volumes"]
    assert "./infra/vault/agent:/vault/config:ro" in vault_agent["volumes"]
    assert "healthcheck" in vault_agent
    assert "vault_keys" in processing_compose["volumes"]
    assert "ROTATION_WEBHOOK_URL" in vault_agent["environment"]
    assert "ROTATION_WEBHOOK_TIMEOUT" in vault_agent["environment"]

    assert (root / "infra/vault/agent/agent.hcl").is_file()
    assert (root / "infra/vault/agent/entrypoint.sh").is_file()
    notify_script = root / "infra/vault/agent/notify-rotation.sh"
    assert notify_script.is_file()
    assert os.access(notify_script, os.X_OK)


def test_flink_services_mount_vault_keys_read_only(
    processing_compose: dict[str, Any],
):
    services = processing_compose["services"]
    for name in ("jobmanager", "taskmanager", "job-submitter"):
        svc = services[name]
        assert "vault_keys:/vault/secrets:ro" in svc["volumes"]
        assert svc["environment"]["VAULT_SECRETS_DIR"] == "/vault/secrets"
        assert "ENVIRONMENT" in svc["environment"]
        assert "JWE_DECRYPT" in svc["environment"]
        assert "JWE_PEER" in svc["environment"]
        assert "JWE_ENCRYPT_OUTPUT" in svc["environment"]
        assert "JWE_OUTPUT_PEER" in svc["environment"]

    assert (
        services["jobmanager"]["depends_on"]["vault-agent"]["condition"]
        == "service_healthy"
    )
    assert (
        services["taskmanager"]["depends_on"]["vault-agent"]["condition"]
        == "service_healthy"
    )


def test_vault_agent_hcl_configures_approle_and_rotation_templates(root: Path):
    hcl = (root / "infra/vault/agent/agent.hcl").read_text(encoding="utf-8")
    assert 'method "approle"' in hcl
    assert "static_secret_render_interval" in hcl
    assert "secret/data/comm/guardian/twin/private" in hcl
    assert "secret/data/comm/guardian/brain/private" in hcl
    assert "secret/data/comm/twin/guardian/public" in hcl
    assert "secret/data/comm/brain/guardian/public" in hcl
    assert "/vault/secrets/comm/guardian/twin/private.json" in hcl
    assert "/vault/secrets/comm/guardian/brain/private.json" in hcl
    assert "/vault/secrets/comm/twin/guardian/public.json" in hcl
    assert "/vault/secrets/comm/brain/guardian/public.json" in hcl
    assert hcl.count("/vault/config/notify-rotation.sh") == 4
    assert hcl.count("exec {") == 4


def test_notify_rotation_script_triggers_post_without_waiting(
    root: Path, tmp_path: Path
):
    if os.name == "nt":
        pytest.skip("Shell script execution is validated on Linux, not Windows")

    if os.name == "nt":
        pytest.skip("Background process timing is validated on Linux, not Windows")

    if shutil.which("wget") is None and shutil.which("curl") is None:
        pytest.skip("Neither wget nor curl installed in test environment")
    # Run the script through sh: Windows cannot execute a .sh file directly
    # (WinError 193), and on Linux this is what the shebang runs anyway.
    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("sh not installed in test environment")

    script = root / "infra/vault/agent/notify-rotation.sh"
    secret_file = tmp_path / "public.json"
    secret_file.write_text(
        json.dumps({"data": {"public_key": "pem", "kid": "kid-rotated-1"}}),
        encoding="utf-8",
    )

    received: list[dict[str, Any]] = []
    event = threading.Event()

    class _SlowWebhookHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            received.append(
                {
                    "path": self.path,
                    "content_type": self.headers.get("Content-Type", ""),
                    "body": json.loads(raw_body),
                }
            )
            event.set()
            # Delay HTTP response to prove notify-rotation.sh returns immediately
            time.sleep(1.0)
            try:
                self.send_response(204)
                self.end_headers()
            except BrokenPipeError:
                pass

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowWebhookHandler)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/rotation-hook"
        env = {
            **os.environ,
            "ROTATION_WEBHOOK_URL": url,
            "ROTATION_WEBHOOK_TIMEOUT": "2",
        }
        start = time.monotonic()
        bash = shutil.which("bash")

        if bash is None:
            pytest.skip("Bash is not installed")

        res = subprocess.run(
            [
                bash,
                str(script),
                "comm/twin/guardian/public",
                str(secret_file),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = time.monotonic() - start
        assert res.returncode == 0
        # Script returns immediately without waiting for the 1.0s delayed HTTP response
        assert elapsed < 0.5
        assert event.wait(timeout=3.0)
        assert len(received) == 1
        assert received[0]["path"] == "/rotation-hook"
        assert "application/json" in received[0]["content_type"]
        body = received[0]["body"]
        assert body["rotation"] is True
        assert body["event"] == "key_rotated"
        assert body["channel"] == "comm/twin/guardian/public"
        assert body["kid"] == "kid-rotated-1"

        # No configured URL or unreachable target still passes cleanly without failing
        res_empty = subprocess.run(
            [
                bash,
                str(script),
                "comm/twin/guardian/public",
                str(secret_file),
            ],
            env={"PATH": os.environ.get("PATH", "")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_empty.returncode == 0
    finally:
        server.shutdown()
        server.server_close()
