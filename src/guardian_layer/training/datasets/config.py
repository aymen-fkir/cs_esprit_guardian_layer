"""S3 settings for training dataset downloads."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from guardian_layer.mlops.credentials import read_secret_file


@dataclass(frozen=True)
class S3Settings:
    endpoint: str
    region: str
    access_key: str
    secret_key: str


def _read_environment_value(root: Path, names: tuple[str, ...]) -> str | None:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    env_file = root / ".env"
    if not env_file.is_file():
        return None
    values: dict[str, str] = {}
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return next((values[name] for name in names if values.get(name)), None)


def load_s3_settings(root: Path) -> S3Settings:
    endpoint = _read_environment_value(
        root, ("SUPABASE_S3_ENDPOINT", "MLFLOW_S3_ENDPOINT_URL")
    )
    region = _read_environment_value(root, ("SUPABASE_S3_REGION", "MLFLOW_S3_REGION"))
    if not endpoint:
        raise ValueError(
            "Set SUPABASE_S3_ENDPOINT or MLFLOW_S3_ENDPOINT_URL in the "
            "environment or repository .env file."
        )
    if not region:
        raise ValueError(
            "Set SUPABASE_S3_REGION or MLFLOW_S3_REGION in the "
            "environment or repository .env file."
        )
    return S3Settings(
        endpoint,
        region,
        read_secret_file(root, "s3_access_key.txt"),
        read_secret_file(root, "s3_secret_key.txt"),
    )
