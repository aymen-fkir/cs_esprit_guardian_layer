"""Async HTTP/1.1 keep-alive + gzip client for InfluxDB ``/api/v2/write``."""

from __future__ import annotations

import asyncio
import gzip
from collections.abc import Awaitable, Callable

import httpx

from guardian_layer.utils.logger import get_logger

from ..constants import (
    ERROR_CODE_INFLUX_TIMEOUT,
    ERROR_CODE_INFLUX_UNREACHABLE,
    ERROR_CODE_INFLUX_WRITE,
    RETRYABLE_HTTP_STATUSES,
    SIGNAL_INFLUX_TIMEOUT,
    SIGNAL_INFLUX_UNREACHABLE,
    SIGNAL_INFLUX_WRITE_ERROR,
)
from ..exceptions import InfluxWriteError

logger = get_logger(__name__)


class AsyncInfluxHttpClient:
    """Async HTTP/1.1 keep-alive + gzip client for InfluxDB ``/api/v2/write``."""

    def __init__(
        self,
        url: str,
        *,
        org: str,
        bucket: str,
        token: str,
        max_attempts: int = 5,
        initial_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        request_timeout_seconds: float = 10.0,
        enable_gzip: bool = True,
        http: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("INFLUXDB_MAX_ATTEMPTS must be at least 1")
        self._url = url.rstrip("/")
        self._org = org
        self._bucket = bucket
        self._token = token
        self._max_attempts = max_attempts
        self._initial_backoff_seconds = initial_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._request_timeout_seconds = request_timeout_seconds
        self._enable_gzip = enable_gzip
        self._owns_http = http is None
        self._http: httpx.AsyncClient | None = http
        self._sleep = sleep

    def _ensure_http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                base_url=self._url,
                timeout=self._request_timeout_seconds,
                limits=httpx.Limits(
                    max_connections=32,
                    max_keepalive_connections=16,
                ),
            )
        return self._http

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    def close(self) -> None:
        if not self._owns_http or self._http is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.aclose())
        else:
            loop.create_task(self.aclose())

    async def write_batch(self, line_protocol: str) -> None:
        """Send one newline-delimited line-protocol batch to InfluxDB with retries."""
        if not line_protocol:
            return

        client = self._ensure_http()
        raw_bytes = line_protocol.encode("utf-8")
        headers = {
            "Authorization": f"Token {self._token}",
            "Content-Type": "text/plain; charset=utf-8",
            "Accept": "application/json",
        }
        if self._enable_gzip:
            body = gzip.compress(raw_bytes, compresslevel=1)
            headers["Content-Encoding"] = "gzip"
        else:
            body = raw_bytes

        params = {
            "org": self._org,
            "bucket": self._bucket,
            "precision": "us",
        }

        last_error: Exception | None = None
        last_status: int | None = None

        for attempt in range(self._max_attempts):
            try:
                response = await client.post(
                    "/api/v2/write",
                    params=params,
                    content=body,
                    headers=headers,
                )
                if response.status_code < 300:
                    return
                last_status = response.status_code
                retryable = (
                    response.status_code in RETRYABLE_HTTP_STATUSES
                    or 500 <= response.status_code < 600
                )
                detail = response.text.strip() or response.reason_phrase
                if not retryable:
                    raise InfluxWriteError(
                        f"InfluxDB rejected batch with HTTP {response.status_code}: "
                        f"{detail}",
                        signal=SIGNAL_INFLUX_WRITE_ERROR,
                        error_code=ERROR_CODE_INFLUX_WRITE,
                    )
                last_error = RuntimeError(f"HTTP {response.status_code}: {detail}")
            except httpx.TransportError as exc:
                last_error = exc
                last_status = None

            if attempt + 1 >= self._max_attempts:
                break

            delay = min(
                self._initial_backoff_seconds * (2**attempt),
                self._max_backoff_seconds,
            )
            logger.warning(
                "InfluxDB batch write failed; retrying",
                attempt=attempt + 1,
                max_attempts=self._max_attempts,
                delay_s=delay,
                error=str(last_error),
            )
            await self._sleep(delay)

        is_timeout = (
            isinstance(last_error, httpx.TimeoutException) or last_status == 408
        )
        raise InfluxWriteError(
            f"InfluxDB batch write failed after {self._max_attempts} attempts: "
            f"{type(last_error).__name__}: {last_error}",
            signal=SIGNAL_INFLUX_TIMEOUT if is_timeout else SIGNAL_INFLUX_UNREACHABLE,
            error_code=(
                ERROR_CODE_INFLUX_TIMEOUT
                if is_timeout
                else ERROR_CODE_INFLUX_UNREACHABLE
            ),
        ) from last_error
