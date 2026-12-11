from pathlib import Path

import pytest
from pydantic import ValidationError

from guardian_layer.consumer_producer.action_taker.utils.settings import (
    JweSettings,
    KafkaSettings,
    McpSettings,
    get_settings,
)

ENV = "ACTION_TAKER_CONFIG"


def write_yaml(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_settings_load_from_named_yaml(tmp_path, monkeypatch):
    config = write_yaml(
        tmp_path / "settings.yaml", "rules:\n  repeat_threshold: 7\ndry_run: false\n"
    )
    monkeypatch.setenv(ENV, str(config))
    settings = get_settings()
    assert settings.rules.repeat_threshold == 7
    assert settings.dry_run is False
    assert settings.kafka.group_id == "action-taker-processor"  # default kept


def test_named_yaml_missing_raises(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, str(tmp_path / "nope.yaml"))
    with pytest.raises(FileNotFoundError):
        get_settings()


def test_unknown_key_is_rejected(tmp_path, monkeypatch):
    # extra="forbid": a password in the YAML is refused, it comes only from the file
    config = write_yaml(tmp_path / "settings.yaml", "kafka:\n  password: abc\n")
    monkeypatch.setenv(ENV, str(config))
    with pytest.raises(ValidationError):
        get_settings()


def test_repo_settings_yaml_loads(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv("ACTION_TAKER_DRY_RUN", raising=False)
    settings = get_settings()
    assert settings.dry_run is False
    assert settings.kafka.dlq_topic == "telemetry-dlq"
    assert settings.kafka.anomaly_topic == "telemetry-anomaly"
    assert settings.mcp.timeout == 3.0


def test_env_var_overrides_dry_run(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("ACTION_TAKER_DRY_RUN", "false")
    settings = get_settings()
    assert settings.dry_run is False


def test_client_config_reads_password_file(tmp_path):
    secret = tmp_path / "password.txt"
    secret.write_text("ab12\n", encoding="utf-8")
    config = KafkaSettings(password_file=secret).client_config()
    assert config["sasl.password"] == "ab12"
    assert config["sasl.username"] == "action_taker"
    assert config["group.id"] == "action-taker-processor"
    assert config["security.protocol"] == "SASL_SSL"
    # str(Path) so the expected separator matches the OS (\ on Windows, / on Linux)
    assert config["ssl.ca.location"] == str(Path("/etc/kafka/secrets/ca.crt"))
    assert config["sasl.mechanism"] == "PLAIN"
    assert config["enable.auto.commit"] is False
    assert config["auto.offset.reset"] == "earliest"


def test_client_config_missing_password_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        KafkaSettings(password_file=tmp_path / "missing.txt").client_config()


def test_password_not_in_settings_repr(tmp_path):
    secret = tmp_path / "password.txt"
    secret.write_text("ab12", encoding="utf-8")
    kafka = KafkaSettings(password_file=secret)
    kafka.client_config()
    assert "ab12" not in repr(kafka)
    assert "ab12" not in kafka.model_dump_json()


def test_mcp_url_defaults_to_8740_and_honors_mtls_env_overrides(monkeypatch, tmp_path):
    for var in (
        "MCP_URL",
        "MCP_CA_CERT",
        "MCP_CLIENT_CERT",
        "MCP_CLIENT_KEY",
        "MCP_TLS_MIN_VERSION",
        "MCP_CHECK_HOSTNAME",
    ):
        monkeypatch.delenv(var, raising=False)

    default = McpSettings()
    assert default.url == "https://host.docker.internal:8740/mcp"
    assert default.tls_min_version == "1.3"
    assert default.check_hostname is True

    ca = tmp_path / "triplet-ca.cert.pem"
    cert = tmp_path / "guardian.cert.pem"
    key = tmp_path / "guardian.key.pem"
    monkeypatch.setenv("MCP_URL", "https://twin-host:8740/mcp")
    monkeypatch.setenv("MCP_CA_CERT", str(ca))
    monkeypatch.setenv("MCP_CLIENT_CERT", str(cert))
    monkeypatch.setenv("MCP_CLIENT_KEY", str(key))
    monkeypatch.setenv("MCP_TLS_MIN_VERSION", "1.2")
    monkeypatch.setenv("MCP_CHECK_HOSTNAME", "false")

    overridden = McpSettings()
    assert overridden.url == "https://twin-host:8740/mcp"
    assert overridden.ca_cert == ca
    assert overridden.client_cert == cert
    assert overridden.client_key == key
    assert overridden.tls_min_version == "1.2"
    assert overridden.check_hostname is False


def test_jwe_settings_active_only_in_prod(monkeypatch, tmp_path):
    monkeypatch.setenv("ENVIRONMENT", "dev")
    monkeypatch.delenv("JWE_DECRYPT", raising=False)
    monkeypatch.delenv("JWE_PEER", raising=False)
    monkeypatch.delenv("ACTION_TAKER_JWE_PEER", raising=False)
    monkeypatch.delenv("VAULT_SECRETS_DIR", raising=False)
    assert JweSettings().active is False

    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("VAULT_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv("ACTION_TAKER_JWE_PEER", "guardian")
    monkeypatch.setenv("VAULT_ROTATION_GRACE_SECONDS", "1800")
    prod = JweSettings()
    assert prod.active is True
    assert prod.vault_secrets_dir == tmp_path
    assert prod.peer == "guardian"
    assert prod.rotation_grace_seconds == 1800.0

    monkeypatch.setenv("JWE_DECRYPT", "false")
    assert JweSettings().active is False


def test_mcp_certs_resolve_from_vault_in_prod_and_secrets_in_dev(monkeypatch, tmp_path):
    for var in (
        "MCP_CA_CERT",
        "MCP_CLIENT_CERT",
        "MCP_CLIENT_KEY",
        "VAULT_SECRETS_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    # Prod: resolves from VAULT_SECRETS_DIR/mcp/guardian/* (+ optional mcp/ca.crt)
    mcp_dir = tmp_path / "mcp"
    (mcp_dir / "guardian").mkdir(parents=True)
    (mcp_dir / "ca.crt").write_text("CA-PEM", encoding="utf-8")
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("VAULT_SECRETS_DIR", str(tmp_path))

    prod = McpSettings()
    assert prod.client_cert == mcp_dir / "guardian" / "guardian.cert.pem"
    assert prod.client_key == mcp_dir / "guardian" / "guardian.key.pem"
    assert prod.ca_cert == mcp_dir / "ca.crt"

    # Dev: resolves from secrets/dev/ (or secrets/ fallback) when /run/secrets is absent
    monkeypatch.setenv("ENVIRONMENT", "dev")
    dev = McpSettings()
    assert dev.client_cert is not None and dev.client_cert.name == "guardian.cert.pem"
    assert dev.client_key is not None and dev.client_key.name == "guardian.key.pem"
    assert dev.client_cert.parent.name in ("dev", "secrets")
    assert dev.client_key.parent.name in ("dev", "secrets")
