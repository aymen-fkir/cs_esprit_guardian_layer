"""Settings of the log setup job, read only from config/opensearch.yaml.

Set GUARDIAN_OPENSEARCH_CONFIG to read another file (it must exist). Paths in the
YAML are relative to the project root.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, FiniteFloat, PositiveInt
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from guardian_layer.utils.helpers import find_project_root


class OpenSearchSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid")

    host: str
    port: int
    user: str
    password_file: Path
    ca_file: Path
    retention_days: PositiveInt
    policy_id: str
    template_name: str
    index_pattern: str
    max_attempts: PositiveInt
    request_timeout_s: Annotated[FiniteFloat, Field(gt=0)]

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        *args: PydanticBaseSettingsSource,
        **kwargs: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # YAML only: env vars and init arguments are left out on purpose
        override = os.environ.get("GUARDIAN_OPENSEARCH_CONFIG")
        if override:
            path = Path(override)
            # the YAML source skips a missing file; an explicitly named one is a mistake
            if not path.is_file():
                raise FileNotFoundError(
                    f"GUARDIAN_OPENSEARCH_CONFIG file not found: {path}"
                )
        else:
            root = find_project_root()
            if root is None:
                raise FileNotFoundError("project root not found for opensearch.yaml")
            path = root / "config" / "opensearch.yaml"
        return (
            YamlConfigSettingsSource(
                settings_cls, yaml_file=path, yaml_file_encoding="utf-8"
            ),
        )


@lru_cache(maxsize=1)
def get_opensearch_settings() -> OpenSearchSettings:
    return OpenSearchSettings()  # pyright: ignore[reportCallIssue]


def reset_opensearch_settings() -> None:
    get_opensearch_settings.cache_clear()
