"""Client factories for dataset builder storage backends."""

from __future__ import annotations

from typing import Any

from guardian_layer.ai.dataset_builder.storage.settings import (
    SupabaseS3Settings,
    SupabaseStorageSettings,
)


def build_supabase_client(settings: SupabaseStorageSettings) -> Any:
    """Build the official Supabase client from validated settings."""
    from supabase import create_client

    return create_client(settings.url, settings.key)


def build_s3_client(settings: SupabaseS3Settings) -> Any:
    """Build a boto3 S3 client for the Supabase S3-compatible endpoint."""
    try:
        import boto3
    except ModuleNotFoundError as exc:
        raise RuntimeError("boto3 is required for Supabase S3 uploads") from exc
    return boto3.client(
        "s3",
        endpoint_url=settings.endpoint,
        aws_access_key_id=settings.key_id,
        aws_secret_access_key=settings.secret_key,
        region_name=settings.region,
    )
