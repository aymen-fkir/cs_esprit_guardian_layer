"""Pydantic settings for dataset builder storage credentials."""

from __future__ import annotations

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SupabaseStorageSettings(BaseSettings):
    """Credentials for the Supabase Storage HTTP client."""

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    url: str = Field(validation_alias=AliasChoices("SUPABASE_URL"))
    key: str = Field(
        validation_alias=AliasChoices("SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_KEY")
    )
    bucket: str = "datasets"

    @field_validator("url", "key", mode="before")
    @classmethod
    def _strip_required(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("url")
    @classmethod
    def _rstrip_url(cls, value: str) -> str:
        return value.rstrip("/")


class SupabaseS3Settings(BaseSettings):
    """Credentials for the Supabase S3-compatible storage endpoint."""

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    endpoint: str = Field(
        validation_alias=AliasChoices("SUPABASE_S3_ENDPOINT", "S3_ENDPOINT", "EndPoint")
    )
    key_id: str = Field(
        validation_alias=AliasChoices(
            "SUPABASE_S3_KEY_ID", "AWS_ACCESS_KEY_ID", "KeyId"
        )
    )
    secret_key: str = Field(
        validation_alias=AliasChoices(
            "SUPABASE_S3_SECRET_KEY", "AWS_SECRET_ACCESS_KEY", "SecretKey"
        )
    )
    region: str = Field(
        default="us-east-1",
        validation_alias=AliasChoices("SUPABASE_S3_REGION"),
    )
    bucket: str = "datasets"

    @field_validator("endpoint", "key_id", "secret_key", mode="before")
    @classmethod
    def _strip_required(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("endpoint")
    @classmethod
    def _rstrip_endpoint(cls, value: str) -> str:
        return value.rstrip("/")
