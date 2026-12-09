"""PyFlink 1.20.x / 2.x compatibility helpers for Async I/O operators."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyflink.datastream.functions import RuntimeContext

if TYPE_CHECKING:
    from pyflink.datastream.functions import AsyncFunction as AsyncFunctionBase

    HAS_ASYNC_FUNCTION = True
else:
    try:
        from pyflink.datastream.functions import AsyncFunction as AsyncFunctionBase

        HAS_ASYNC_FUNCTION = True
    except ImportError:  # pragma: no cover - PyFlink 1.20.x fallback
        HAS_ASYNC_FUNCTION = False

        class AsyncFunctionBase:
            def open(self, runtime_context: RuntimeContext) -> None:
                pass

            def close(self) -> None:
                pass


try:
    from pyflink.datastream import AsyncDataStream

    HAS_ASYNC_DATA_STREAM = True
except ImportError:  # pragma: no cover - PyFlink 1.20.x fallback
    HAS_ASYNC_DATA_STREAM = False
    AsyncDataStream = None  # type: ignore[assignment]

__all__ = [
    "AsyncDataStream",
    "AsyncFunctionBase",
    "HAS_ASYNC_DATA_STREAM",
    "HAS_ASYNC_FUNCTION",
]
