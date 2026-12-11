"""Tests for the Vault Agent sidecar in compose/services/compose.processing.yml."""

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
    raw = (root / "compose/services/compose.processing.yml").read_text(encoding="utf-8")
    return yaml.safe_load(raw)


def test_vault_agent_service_and_shared_volume(
    root: Path, processing_compose: dict[str, Any]
):
    services = processing_compose["services"]
    assert "vault-agent" in services

    vault_agent = services["vault-agent"]
    assert vault_agent["image"].startswith("hashicorp/vault:")
    assert "vault_keys:/vault/secrets" in vault_agent["volumes"]
    assert "../../infra/vault/agent:/vault/config:ro" in vault_agent["volumes"]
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
    for name in (
        "jobmanager",
        "taskmanager",
        "job-submitter",
        "raw-ingestor-submitter",
        "static-check-submitter",
        "model-inference-submitter",
    ):
        svc = services[name]
        assert "vault_keys:/vault/secrets:ro" in svc["volumes"]
        assert svc["environment"]["VAULT_SECRETS_DIR"] == "/vault/secrets"
        assert "ENVIRONMENT" in svc["environment"]
        assert "JWE_DECRYPT" in svc["environment"]
        assert "JWE_PEER" in svc["environment"]
        assert "JWE_ENCRYPT_OUTPUT" in svc["environment"]
        assert "JWE_OUTPUT_PEER" in svc["environment"]
        assert svc["depends_on"]["vault-agent"]["condition"] == "service_healthy"

    for name in ("action-taker",):
        svc = services[name]
        assert "vault_keys:/vault/secrets:ro" in svc["volumes"]
        assert svc["environment"]["VAULT_SECRETS_DIR"] == "/vault/secrets"
        assert "ENVIRONMENT" in svc["environment"]
        assert "JWE_DECRYPT" in svc["environment"]
        assert "JWE_PEER" in svc["environment"]
        assert "MCP_URL" in svc["environment"]
        assert "MCP_CA_CERT" in svc["environment"]
        assert "MCP_CLIENT_CERT" in svc["environment"]
        assert "MCP_CLIENT_KEY" in svc["environment"]
        assert "9999" in svc["group_add"]
        assert svc["depends_on"]["vault-agent"]["condition"] == "service_healthy"

    # Verify vault-agent healthcheck waits for rendered secrets in prod mode
    hc_cmd = " ".join(services["vault-agent"]["healthcheck"]["test"])
    assert "/tmp/vault-agent.ready" in hc_cmd
    for required_file in (
        "/vault/secrets/comm/guardian/twin/private.json",
        "/vault/secrets/comm/guardian/guardian/private.json",
        "/vault/secrets/comm/guardian/guardian/public.json",
        "/vault/secrets/comm/brain/guardian/public.json",
        "/vault/secrets/signing/guardian/private.json",
        "/vault/secrets/mcp/guardian/guardian.cert.pem",
        "/vault/secrets/mcp/guardian/guardian.key.pem",
        "/vault/secrets/broker/kafka/ca.crt",
        "/vault/secrets/broker/kafka/guardian.password",
        "/vault/secrets/broker/kafka/action_taker.password",
    ):
        assert required_file in hc_cmd


def test_vault_agent_hcl_configures_approle_and_rotation_templates(root: Path):
    hcl = (root / "infra/vault/agent/agent.hcl").read_text(encoding="utf-8")
    assert 'method "approle"' in hcl
    assert "static_secret_render_interval" in hcl
    assert "secret/data/comm/guardian/twin/private" in hcl
    assert "secret/data/comm/guardian/brain/private" in hcl
    assert "secret/data/comm/guardian/guardian/private" in hcl
    assert "secret/data/comm/guardian/guardian/public" in hcl
    assert "secret/data/comm/twin/guardian/public" in hcl
    assert "secret/data/comm/brain/guardian/public" in hcl
    assert "/vault/secrets/comm/guardian/twin/private.json" in hcl
    assert "/vault/secrets/comm/guardian/twin/private.prev.json" in hcl
    assert "/vault/secrets/comm/guardian/brain/private.json" in hcl
    assert "/vault/secrets/comm/guardian/brain/private.prev.json" in hcl
    assert "/vault/secrets/comm/guardian/guardian/private.json" in hcl
    assert "/vault/secrets/comm/guardian/guardian/private.prev.json" in hcl
    assert "/vault/secrets/comm/guardian/guardian/public.json" in hcl
    assert "/vault/secrets/comm/guardian/guardian/public.prev.json" in hcl
    assert "/vault/secrets/comm/twin/guardian/public.json" in hcl
    assert "/vault/secrets/comm/twin/guardian/public.prev.json" in hcl
    assert "/vault/secrets/comm/brain/guardian/public.json" in hcl
    assert "/vault/secrets/comm/brain/guardian/public.prev.json" in hcl
    assert "/vault/secrets/broker/kafka/ca.crt" in hcl
    assert "/vault/secrets/broker/kafka/guardian.password" in hcl
    assert "/vault/secrets/broker/kafka/action_taker.password" in hcl
    assert 'secret "secret/data/mcp/guardian"' in hcl
    assert "/vault/secrets/mcp/guardian/guardian.cert.pem" in hcl
    assert "/vault/secrets/mcp/guardian/guardian.key.pem" in hcl
    assert hcl.count("/vault/config/notify-rotation.sh") == 6
    assert hcl.count("exec {") == 6
    assert 'parseInt (printf "%v" .Data.current_version)' in hcl
    assert "($ver | subtract 1)" in hcl
    assert "?version=%d" in hcl
    assert "with secret $prev" in hcl
    assert "10 64" not in hcl

    twin_hcl = (root / "infra/vault/agent/twin-agent.hcl").read_text(encoding="utf-8")
    assert "?version=%d" in twin_hcl
    assert "with secret $prev" in twin_hcl
    assert "secret/data/signing/guardian/public" in twin_hcl
    assert "/vault/secrets/signing/guardian/public.pem" in twin_hcl
    assert "/vault/secrets/signing/guardian/public.json" in twin_hcl
    assert "signing/guardian/private" not in twin_hcl


def test_vault_verdict_signing_policies_separate_sign_and_verify(root: Path):
    guardian_pol = (root / "infra/vault/policies/guardian-app.hcl").read_text(
        encoding="utf-8"
    )
    twin_pol = (root / "infra/vault/policies/twin-app.hcl").read_text(encoding="utf-8")
    brain_pol = (root / "infra/vault/policies/brain-app.hcl").read_text(
        encoding="utf-8"
    )

    assert 'path "secret/data/signing/guardian/private"' in guardian_pol
    assert 'path "secret/data/signing/guardian/public"' in guardian_pol

    for peer_policy in (twin_pol, brain_pol):
        assert 'path "secret/data/signing/guardian/public"' in peer_policy
        assert 'path "secret/metadata/signing/guardian/public"' in peer_policy
        assert "signing/guardian/private" not in peer_policy
        assert "mcp/guardian" not in peer_policy

    assert 'path "secret/data/mcp/guardian"' in guardian_pol
    assert 'path "secret/metadata/mcp/guardian"' in guardian_pol


def test_vault_agent_entrypoint_only_activates_in_prod(root: Path):
    entrypoint = (root / "infra/vault/agent/entrypoint.sh").read_text(encoding="utf-8")
    assert 'if [ "$ENV_MODE" != "prod" ]; then' in entrypoint
    assert "comm/guardian/guardian" in entrypoint


def test_kafka_secret_resolution_switches_between_prod_vault_and_dev_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from guardian_layer.consumer_producer.action_taker.utils.settings import (
        KafkaSettings as ActionTakerKafkaSettings,
    )
    from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
        get_kafka_properties,
    )

    broker_dir = tmp_path / "broker" / "kafka"
    broker_dir.mkdir(parents=True)
    (broker_dir / "ca.crt").write_text("CA-PEM", encoding="utf-8")
    (broker_dir / "guardian.password").write_text("vault-guardian-pw", encoding="utf-8")
    (broker_dir / "action_taker.password").write_text("vault-at-pw", encoding="utf-8")

    # Prod: both resolve from VAULT_SECRETS_DIR/broker/kafka/*
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("VAULT_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv("KAFKA_USERNAME", "guardian")
    monkeypatch.delenv("KAFKA_PASSWORD_FILE", raising=False)
    monkeypatch.delenv("KAFKA_PASSWORD", raising=False)
    monkeypatch.delenv("KAFKA_SSL_CA_LOCATION", raising=False)

    flink_props = get_kafka_properties()
    assert 'password="vault-guardian-pw"' in flink_props["sasl.jaas.config"]
    # the code joins with "/": compare as paths so Windows separators match too
    assert Path(flink_props["ssl.truststore.location"]) == broker_dir / "ca.crt"

    prod_at = ActionTakerKafkaSettings()
    assert prod_at.password_file == broker_dir / "action_taker.password"
    assert prod_at.ssl_ca_location == broker_dir / "ca.crt"

    # Dev: fall back to .env / local secret paths instead of Vault
    monkeypatch.setenv("ENVIRONMENT", "dev")
    monkeypatch.setenv("KAFKA_PASSWORD", "dev-env-pw")
    dev_flink_props = get_kafka_properties()
    assert 'password="dev-env-pw"' in dev_flink_props["sasl.jaas.config"]
    assert dev_flink_props["ssl.truststore.location"] == "/etc/kafka/secrets/ca.crt"

    dev_at = ActionTakerKafkaSettings()
    assert dev_at.password_file == Path("/run/secrets/kafka_action_taker_password")
    assert dev_at.ssl_ca_location == Path("/etc/kafka/secrets/ca.crt")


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
