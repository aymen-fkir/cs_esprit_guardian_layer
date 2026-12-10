"""Fallback ``ProcessFunction`` running ``InfluxAsyncWriter`` on PyFlink 1.20.x."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator

from pyflink.common import Row
from pyflink.datastream.functions import ProcessFunction, RuntimeContext

from .async_writer import InfluxAsyncWriter


class InfluxAsyncProcessAdapter(ProcessFunction):
    """Fallback ``ProcessFunction`` running ``InfluxAsyncWriter`` on a dedicated
    ``asyncio`` event loop thread for PyFlink 1.20.x images without ``AsyncDataStream``.
    """

    def __init__(
        self,
        async_fn: InfluxAsyncWriter,
        *,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__()
        self._async_fn = async_fn
        self._timeout_s = timeout_s

    def open(self, runtime_context: RuntimeContext) -> None:
        self._async_fn.open(runtime_context)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            name="influxdb-async-write-loop",
            daemon=True,
        )
        self._thread.start()

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row, ctx: ProcessFunction.Context
    ) -> Iterator[str]:
        future = asyncio.run_coroutine_threadsafe(
            self._async_fn.async_invoke(value), self._loop
        )
        try:
            results = future.result(timeout=self._timeout_s)
        except TimeoutError:
            future.cancel()
            results = self._async_fn.timeout(value)
        yield from results

    def close(self) -> None:
        if hasattr(self, "_loop") and self._loop.is_running():
            if self._async_fn._client is not None:
                close_fut = asyncio.run_coroutine_threadsafe(
                    self._async_fn._client.aclose(), self._loop
                )
                close_fut.result(timeout=5.0)
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
            self._loop.close()
