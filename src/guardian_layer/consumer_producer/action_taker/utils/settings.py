"""action_taker settings, read from one YAML file (pattern of kafka_producer)."""

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    YamlConfigSettingsSource,
)

from guardian_layer.utils.helpers import find_project_root

CONFIG_ENV = "ACTION_TAKER_CONFIG"
REPO_CONFIG = "src/guardian_layer/consumer_producer/action_taker/utils/settings.yaml"
DEFAULT_MCP_CLIENT_CERT = Path("/run/secrets/guardian_mcp_cert")
DEFAULT_MCP_CLIENT_KEY = Path("/run/secrets/guardian_mcp_key")


class KafkaSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bootstrap_servers: str = "kafka-1:19094,kafka-2:19094,kafka-3:19094"
    username: str = "action_taker"
    # the password itself is never in the YAML: only the path of the mounted secret
    password_file: Path = Path("/run/secrets/kafka_action_taker_password")
    security_protocol: str = "SASL_SSL"
    ssl_ca_location: Path = Path("/etc/kafka/secrets/ca.crt")
    group_id: str = "action-taker-processor"
    dlq_topic: str = "telemetry-dlq"
    anomaly_topic: str = "telemetry-anomaly"
    auto_offset_reset: Literal["earliest", "latest"] = "earliest"
    pause_seconds: float = Field(default=5.0, gt=0)

    def model_post_init(self, context: Any, /) -> None:
        is_prod = os.environ.get("ENVIRONMENT", "dev").strip().lower() == "prod"
        vault_dir = Path(
            os.environ.get("VAULT_SECRETS_DIR", "/vault/secrets").strip()
            or "/vault/secrets"
        )

        bootstrap_override = os.environ.get("KAFKA_BOOTSTRAP", "").strip()
        if bootstrap_override:
            self.bootstrap_servers = bootstrap_override

        pw_override = os.environ.get("KAFKA_PASSWORD_FILE", "").strip()
        if pw_override:
            self.password_file = Path(pw_override)
        elif is_prod and self.password_file == Path(
            "/run/secrets/kafka_action_taker_password"
        ):
            self.password_file = (
                vault_dir / "broker" / "kafka" / f"{self.username}.password"
            )

        ca_override = os.environ.get("KAFKA_SSL_CA_LOCATION", "").strip()
        if ca_override:
            self.ssl_ca_location = Path(ca_override)
        elif is_prod and self.ssl_ca_location == Path("/etc/kafka/secrets/ca.crt"):
            self.ssl_ca_location = vault_dir / "broker" / "kafka" / "ca.crt"

    def client_config(self) -> dict[str, Any]:
        """confluent-kafka Consumer config; never log it, it holds the password."""
        password = SecretStr(self.password_file.read_text(encoding="utf-8").strip())
        config: dict[str, Any] = {
            "bootstrap.servers": self.bootstrap_servers,
            "group.id": self.group_id,
            "security.protocol": self.security_protocol,
            "sasl.mechanism": "PLAIN",
            "sasl.username": self.username,
            "sasl.password": password.get_secret_value(),
            # offsets are committed by hand, after the MCP call (at-least-once)
            "enable.auto.commit": False,
            "auto.offset.reset": self.auto_offset_reset,
        }
        if "SSL" in self.security_protocol:
            config["ssl.ca.location"] = str(self.ssl_ca_location)
        return config


class McpSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = "https://host.docker.internal:8740/mcp"
    ca_cert: Path | None = None
    client_cert: Path | None = DEFAULT_MCP_CLIENT_CERT
    client_key: Path | None = DEFAULT_MCP_CLIENT_KEY
    tls_min_version: Literal["1.2", "1.3"] = "1.3"
    check_hostname: bool = True
    timeout: float = Field(default=3.0, gt=0)
    retry_attempts: int = Field(default=5, ge=1)
    retry_backoff_seconds: float = Field(default=0.5, ge=0)

    def model_post_init(self, context: Any, /) -> None:
        is_prod = os.environ.get("ENVIRONMENT", "dev").strip().lower() == "prod"
        vault_dir = Path(
            os.environ.get("VAULT_SECRETS_DIR", "/vault/secrets").strip()
            or "/vault/secrets"
        )
        root = None if is_prod else find_project_root()

        url_override = os.environ.get("MCP_URL", "").strip()
        if url_override:
            self.url = url_override

        cert_override = os.environ.get("MCP_CLIENT_CERT", "").strip()
        if cert_override:
            self.client_cert = Path(cert_override)
        elif is_prod and self.client_cert == DEFAULT_MCP_CLIENT_CERT:
            self.client_cert = vault_dir / "mcp" / "guardian" / "guardian.cert.pem"
        elif (
            not is_prod
            and self.client_cert == DEFAULT_MCP_CLIENT_CERT
            and not DEFAULT_MCP_CLIENT_CERT.is_file()
            and root is not None
        ):
            dev_cert = root / "secrets" / "dev" / "guardian.cert.pem"
            self.client_cert = (
                dev_cert
                if dev_cert.is_file()
                else root / "secrets" / "guardian.cert.pem"
            )

        key_override = os.environ.get("MCP_CLIENT_KEY", "").strip()
        if key_override:
            self.client_key = Path(key_override)
        elif is_prod and self.client_key == DEFAULT_MCP_CLIENT_KEY:
            self.client_key = vault_dir / "mcp" / "guardian" / "guardian.key.pem"
        elif (
            not is_prod
            and self.client_key == DEFAULT_MCP_CLIENT_KEY
            and not DEFAULT_MCP_CLIENT_KEY.is_file()
            and root is not None
        ):
            dev_key = root / "secrets" / "dev" / "guardian.key.pem"
            self.client_key = (
                dev_key if dev_key.is_file() else root / "secrets" / "guardian.key.pem"
            )

        ca_override = os.environ.get("MCP_CA_CERT", "").strip()
        if ca_override:
            self.ca_cert = Path(ca_override)
        elif is_prod and self.ca_cert is None:
            vault_ca = vault_dir / "mcp" / "ca.crt"
            if vault_ca.is_file():
                self.ca_cert = vault_ca
        elif not is_prod and self.ca_cert is None:
            docker_ca = Path("/run/secrets/triplet_ca_cert")
            if docker_ca.is_file():
                self.ca_cert = docker_ca
            elif root is not None:
                for local_ca in (
                    root / "secrets" / "dev" / "triplet-ca.cert.pem",
                    root / "secrets" / "triplet-ca.cert.pem",
                ):
                    if local_ca.is_file():
                        self.ca_cert = local_ca
                        break

        tls_override = os.environ.get("MCP_TLS_MIN_VERSION", "").strip()
        if tls_override in ("1.2", "1.3"):
            self.tls_min_version = tls_override  # type: ignore[assignment]

        hostname_override = os.environ.get("MCP_CHECK_HOSTNAME", "").strip().lower()
        if hostname_override:
            self.check_hostname = hostname_override in ("1", "true", "yes")


class JweSettings(BaseModel):
    """Inbound JWE decryption settings (active only in ``ENVIRONMENT=prod``)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    vault_secrets_dir: Path = Path("/vault/secrets")
    peer: str = "guardian"
    rotation_grace_seconds: float = Field(default=3600.0, ge=0)

    def model_post_init(self, context: Any, /) -> None:
        decrypt_override = os.environ.get("JWE_DECRYPT", "").strip().lower()
        if decrypt_override:
            self.enabled = decrypt_override in ("1", "true", "yes")

        vault_override = os.environ.get("VAULT_SECRETS_DIR", "").strip()
        if vault_override:
            self.vault_secrets_dir = Path(vault_override)

        peer_override = (
            os.environ.get("ACTION_TAKER_JWE_PEER", "").strip()
            or os.environ.get("JWE_PEER", "").strip()
        )
        if peer_override:
            self.peer = peer_override.lower()

        grace_override = os.environ.get("VAULT_ROTATION_GRACE_SECONDS", "").strip()
        if grace_override:
            self.rotation_grace_seconds = float(grace_override)

    @property
    def active(self) -> bool:
        """True only when running in ``prod`` and JWE decryption is enabled."""
        is_prod = os.environ.get("ENVIRONMENT", "dev").strip().lower() == "prod"
        return is_prod and self.enabled


class RuleSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repeat_threshold: int = Field(default=3, ge=1)
    repeat_window_seconds: float = Field(default=60.0, gt=0)


class Settings(BaseSettings):
    kafka: KafkaSettings = Field(default_factory=KafkaSettings)
    mcp: McpSettings = Field(default_factory=McpSettings)
    jwe: JweSettings = Field(default_factory=JweSettings)
    rules: RuleSettings = Field(default_factory=RuleSettings)
    dry_run: bool = True  # log the intended action without calling MCP

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        *args: PydanticBaseSettingsSource,
        **kwargs: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            EnvSettingsSource(settings_cls, env_prefix="ACTION_TAKER_"),
            YamlConfigSettingsSource(
                settings_cls, yaml_file=config_path(), yaml_file_encoding="utf-8"
            ),
        )


def config_path() -> Path:
    """The YAML to read: $ACTION_TAKER_CONFIG, else the one in the repository.

    A missing file is an error: the YAML source would silently fall back to the
    defaults, and dry_run would then be the only thing standing between a typo in
    a path and a service acting on devices with settings nobody chose.
    """
    override = os.environ.get(CONFIG_ENV)
    if override:
        path = Path(override)
    else:
        root = find_project_root()
        if root is None:
            raise FileNotFoundError(f"{CONFIG_ENV} is not set and no project root")
        path = root / REPO_CONFIG
    if not path.is_file():
        raise FileNotFoundError(f"action_taker settings file not found: {path}")
    return path


def get_settings() -> Settings:
    return Settings()
