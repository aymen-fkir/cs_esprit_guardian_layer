"""S3 client creation and protocol."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol, cast

import boto3

from guardian_layer.training.datasets.config import S3Settings


class Paginator(Protocol):
    def paginate(self, **kwargs: object) -> Iterable[Mapping[str, object]]: ...


class S3Client(Protocol):
    def get_paginator(self, operation_name: str) -> Paginator: ...

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None: ...

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> object: ...

    def head_object(self, *, Bucket: str, Key: str) -> Mapping[str, object]: ...


def create_s3_client(settings: S3Settings) -> S3Client:
    return cast(
        S3Client,
        boto3.client(
            "s3",
            endpoint_url=settings.endpoint,
            aws_access_key_id=settings.access_key,
            aws_secret_access_key=settings.secret_key,
            region_name=settings.region,
        ),
    )
