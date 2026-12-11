"""PyFlink ``AsyncFunction`` writing gzipped line-protocol batches to InfluxDB."""

from __future__ import annotations

import os
from typing import cast

from pyflink.common import Row
from pyflink.datastream.functions import RuntimeContext

from guardian_layer.consumer_producer.kafka_consumer.shared.async_compat import (
    AsyncFunctionBase,
)
from guardian_layer.utils.logger import get_logger

from ..client.influx_http import AsyncInfluxHttpClient
from ..constants import ERROR_CODE_INFLUX_TIMEOUT, SIGNAL_INFLUX_TIMEOUT
from ..exceptions import InfluxWriteError
from ..helpers.dlq import influx_dlq_record
from ..helpers.env import env_flag

logger = get_logger(__name__)


class InfluxAsyncWriter(AsyncFunctionBase):
    """PyFlink ``AsyncFunction`` writing gzipped line-protocol batches to InfluxDB.

    Returns ``[]`` on success and ``[dlq_json]`` on failure (after logging an
    explicit ``ERROR`` with ``signal`` and ``reason``), so failed batches route
    directly to ``telemetry-dlq`` without stalling the stream.
    """

    def __init__(
        self,
        url: str | None = None,
        org: str | None = None,
        bucket: str | None = None,
        token_file: str | None = None,
        max_attempts: int | None = None,
        initial_backoff_seconds: float | None = None,
        max_backoff_seconds: float | None = None,
        request_timeout_seconds: float | None = None,
        enable_gzip: bool | None = None,
    ) -> None:
        super().__init__()
        if max_attempts is not None and max_attempts < 1:
            raise ValueError("INFLUXDB_MAX_ATTEMPTS must be at least 1")
        self._url = url
        self._org = org
        self._bucket = bucket
        self._token_file = token_file
        self._max_attempts = max_attempts
        self._initial_backoff_seconds = initial_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._request_timeout_seconds = request_timeout_seconds
        self._enable_gzip = enable_gzip
        self._client: AsyncInfluxHttpClient | None = None

    def open(self, runtime_context: RuntimeContext) -> None:
        self._resolved_url = self._url or os.getenv(
            "INFLUXDB_URL", "http://influxdb:8086"
        )
        self._resolved_org = self._org or os.getenv("INFLUXDB_ORG", "guardian")
        self._resolved_bucket = self._bucket or os.getenv(
            "INFLUXDB_BUCKET", "telemetry"
        )
        resolved_token_file = self._token_file or os.getenv(
            "INFLUXDB_TOKEN_FILE", "/run/secrets/influxdb_token"
        )
        self._resolved_max_attempts = (
            self._max_attempts
            if self._max_attempts is not None
            else int(os.getenv("INFLUXDB_MAX_ATTEMPTS", "5"))
        )
        self._resolved_initial_backoff_seconds = (
            self._initial_backoff_seconds
            if self._initial_backoff_seconds is not None
            else float(os.getenv("INFLUXDB_INITIAL_BACKOFF_SECONDS", "1"))
        )
        self._resolved_max_backoff_seconds = (
            self._max_backoff_seconds
            if self._max_backoff_seconds is not None
            else float(os.getenv("INFLUXDB_MAX_BACKOFF_SECONDS", "30"))
        )
        self._resolved_timeout_seconds = (
            self._request_timeout_seconds
            if self._request_timeout_seconds is not None
            else float(os.getenv("INFLUXDB_REQUEST_TIMEOUT_SECONDS", "10"))
        )
        self._resolved_enable_gzip = (
            self._enable_gzip
            if self._enable_gzip is not None
            else env_flag("INFLUXDB_ENABLE_GZIP", default=True)
        )
        if self._resolved_max_attempts < 1:
            raise ValueError("INFLUXDB_MAX_ATTEMPTS must be at least 1")

        if self._client is None:
            try:
                with open(resolved_token_file, encoding="utf-8") as token_file:
                    token = token_file.read().strip()
            except OSError as exc:
                raise RuntimeError(
                    f"Failed to read InfluxDB token from {resolved_token_file}: {exc}"
                ) from exc
            if not token:
                raise RuntimeError(
                    f"InfluxDB token file is empty: {resolved_token_file}"
                )

            self._client = AsyncInfluxHttpClient(
                self._resolved_url,
                org=self._resolved_org,
                bucket=self._resolved_bucket,
                token=token,
                max_attempts=self._resolved_max_attempts,
                initial_backoff_seconds=self._resolved_initial_backoff_seconds,
                max_backoff_seconds=self._resolved_max_backoff_seconds,
                request_timeout_seconds=self._resolved_timeout_seconds,
                enable_gzip=self._resolved_enable_gzip,
            )

    def _route_dlq(
        self,
        *,
        signal: str,
        reason: str,
        error_code: str,
        shard: str,
        batch_size: int,
        sample_line: str,
    ) -> list[str]:
        logger.error(
            "InfluxDB batch write failed; routing batch to DLQ",
            signal=signal,
            reason=reason,
            error_code=error_code,
            shard=shard,
            batch_size=batch_size,
            url=self._resolved_url,
            org=self._resolved_org,
            bucket=self._resolved_bucket,
        )
        return [
            influx_dlq_record(
                signal=signal,
                reason=reason,
                error_code=error_code,
                shard=shard,
                batch_size=batch_size,
                url=self._resolved_url,
                org=self._resolved_org,
                bucket=self._resolved_bucket,
                sample_line=sample_line,
            )
        ]

    async def async_invoke(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row
    ) -> list[str]:
        shard = cast(str, value[0])
        batch_size = int(cast(int, value[1]))
        payload = cast(str, value[2])
        if not payload:
            return []

        assert self._client is not None
        try:
            await self._client.write_batch(payload)
        except InfluxWriteError as exc:
            sample = payload.split("\n", 1)[0]
            return self._route_dlq(
                signal=exc.signal,
                reason=exc.reason,
                error_code=exc.error_code,
                shard=shard,
                batch_size=batch_size,
                sample_line=sample,
            )
        return []

    def timeout(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row
    ) -> list[str]:
        shard = cast(str, value[0]) if len(value) > 0 else "unknown"
        batch_size = int(cast(int, value[1])) if len(value) > 1 else 0
        payload = cast(str, value[2]) if len(value) > 2 else ""
        sample = payload.split("\n", 1)[0] if payload else ""
        reason = (
            f"Async InfluxDB batch write timed out for shard {shard} "
            f"(batch_size={batch_size}, url={self._resolved_url})"
        )
        return self._route_dlq(
            signal=SIGNAL_INFLUX_TIMEOUT,
            reason=reason,
            error_code=ERROR_CODE_INFLUX_TIMEOUT,
            shard=shard,
            batch_size=batch_size,
            sample_line=sample,
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


# Alias preserved for callers referencing the previous class name
InfluxDBWriter = InfluxAsyncWriter
