"""Centralized logging configuration for guardian_layer.

This module provides a simple, extensible logging
interface using Python's standard logging.
Logging defaults to WARNING level (shows warnings and errors) but can be customized via
the GUARDIAN_LAYER_LOG environment variable or programmatic API.

Environment Variable:
    GUARDIAN_LAYER_LOG: Control logging behavior
        - Not set: WARNING and above (default, shows warnings and errors)
        - off/false/0/disabled/none: Disable logging
        - error/1: ERROR level only
        - warning/2: WARNING and above (same as default)
        - info/3: INFO and above
        - debug/4: DEBUG and above (most verbose)

Example:
    >>> from guardian_layer.logger import get_logger
    >>> logger = get_logger(__name__)
    >>> logger.info("Processing request")

    >>> # Configure programmatically
    >>> import guardian_layer
    >>> guardian_layer.logger.configure("debug")
    >>> guardian_layer.logger.configure("off")  # Disable

"""

import json
import logging
import os
import queue
import sys
import threading
from collections.abc import MutableMapping
from datetime import UTC, datetime
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

# Name of the root logger and environment variable for this project
PROJECT_LOGGER_NAME = "guardian_layer"
ENV_VAR_NAME = "GUARDIAN_LAYER_LOG"

# Track if we've configured the logger
_configured = False

DISABLED_LOG_LEVEL = 9001  # It's over 9000!

# Default configuration
DEFAULT_LOG_LEVEL = "WARNING"
DEFAULT_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s"
)


def _parse_log_setting(value: str | None) -> tuple[bool, str]:
    """Parse GUARDIAN_LAYER_LOG environment variable.

    Args:
        value: The value of GUARDIAN_LAYER_LOG environment variable

    Returns:
        (enabled, level) tuple where enabled is bool and level is string

    """
    # If not set (None or empty), default to WARNING level (show warnings and errors)
    if not value:
        return True, DEFAULT_LOG_LEVEL

    value = value.lower().strip()

    # Handle explicit disable cases
    if value in ("off", "false", "0", "disabled", "none"):
        return False, DEFAULT_LOG_LEVEL

    # Handle numeric levels
    level_map = {
        "1": "ERROR",
        "2": "WARNING",
        "3": "INFO",
        "4": "DEBUG",
    }
    if value in level_map:
        return True, level_map[value]

    # Handle string levels
    if value.upper() in ("ERROR", "WARNING", "INFO", "DEBUG"):
        return True, value.upper()

    # If set to something unclear (e.g., "true", "on"), enable at WARNING level
    return True, DEFAULT_LOG_LEVEL


def _configure_default() -> None:
    """Configure logger with default settings if not already configured.

    Default behavior:
    - Logging at WARNING level (shows warnings and errors)
    - Can be disabled with GUARDIAN_LAYER_LOG=off
    - Can be made more verbose with GUARDIAN_LAYER_LOG=info or GUARDIAN_LAYER_LOG=debug
    - Can be explicitly left unconfigured with GUARDIAN_LAYER_LOG=unconfigured
    - Supports hierarchical loggers (e.g., guardian_layer.core.base)
    """
    global _configured

    if _configured:
        return

    # Parse GUARDIAN_LAYER_LOG environment variable
    guardian_layer_log = os.getenv(ENV_VAR_NAME)

    if guardian_layer_log == "unconfigured":
        # Special case to leave logging unconfigured by this module,
        # so e.g. pytest can capture logs without interference.
        _configured = True
        return

    configure(guardian_layer_log)


LOG_RECORD_RESERVED_KEYS = {
    key: f"_{key}" for key in logging.makeLogRecord({}).__dict__
}
ELASTICSEARCH_ENV_VARS = (
    "GUARDIAN_ELASTICSEARCH_URL",
    "ELASTICSEARCH_URL",
    "GUARDIAN_LOG_ELASTICSEARCH_URL",
)


def get_elasticsearch_url() -> str:
    """Return the configured Elasticsearch endpoint, if any."""
    for env_var in ELASTICSEARCH_ENV_VARS:
        value = os.getenv(env_var)
        if value:
            return value.rstrip("/")
    return ""


class AsyncElasticSearchHandler(logging.Handler):
    """Queue log records and flush them to Elasticsearch in a background thread.

    The handler never blocks the application thread while writing to the database.
    It copies the record into an in-memory queue and lets a worker thread send a
    small bulk payload to the configured Elasticsearch endpoint.
    """

    def __init__(self, endpoint: str | None = None) -> None:
        super().__init__()
        self.endpoint = (endpoint or get_elasticsearch_url()).rstrip("/")
        self.index_name = "guardian-logs"
        self.queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1000)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._drain_queue, daemon=True)
        self._worker.start()

    def emit(self, record: logging.LogRecord) -> None:
        if not self.endpoint:
            return
        try:
            payload: dict[str, Any] = {
                "timestamp": datetime.now(UTC).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": self.format(record),
            }
            context = {
                key: value
                for key, value in record.__dict__.items()
                if key not in LOG_RECORD_RESERVED_KEYS
                and key not in {"asctime", "message"}
                and not key.startswith("_")
            }
            if context:
                payload["context"] = context
            self.queue.put_nowait(payload)
        except queue.Full:
            self.handleError(record)
        except Exception:
            self.handleError(record)

    def _drain_queue(self) -> None:
        while not self._stop_event.is_set():
            items: list[dict[str, Any]] = []
            while len(items) < 50:
                try:
                    item = self.queue.get(timeout=0.25)
                except queue.Empty:
                    break
                items.append(item)
                if self.queue.empty():
                    break
            if items:
                self._flush(items)

    def _flush(self, items: list[dict[str, Any]]) -> None:
        if not self.endpoint or not items:
            return
        bulk_lines = []
        for item in items:
            bulk_lines.append(json.dumps({"index": {"_index": self.index_name}}))
            bulk_lines.append(json.dumps(item, default=str))
        body = "\n".join(bulk_lines) + "\n"
        request = urllib_request.Request(
            f"{self.endpoint}/{self.index_name}/_bulk",
            data=body.encode("utf-8"),
            headers={"Content-Type": "application/x-ndjson"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(request, timeout=2) as response:
                result = json.loads(response.read())
            if result.get("errors"):
                sys.stderr.write(
                    "Elasticsearch rejected one or more guardian log records.\n"
                )
        except (urllib_error.URLError, TimeoutError, OSError) as exc:
            sys.stderr.write(f"Unable to send guardian logs to Elasticsearch: {exc}\n")
        except (json.JSONDecodeError, AttributeError) as exc:
            sys.stderr.write(f"Invalid Elasticsearch bulk response: {exc}\n")

    def close(self) -> None:
        self._stop_event.set()
        try:
            while True:
                item = self.queue.get_nowait()
                self._flush([item])
        except queue.Empty:
            pass
        super().close()


class LoggerAdapter(logging.LoggerAdapter):
    """Adapter to support loguru-style keyword arguments.

    This allows backwards compatibility with code that uses loguru's pattern:
        logger.debug("message", key=value)

    Standard logging doesn't support arbitrary kwargs, so we move them into
    the 'extra' dict to preserve structured logging data.
    """

    def process(
        self,
        msg: str,
        kwargs: MutableMapping[str, Any],
    ) -> tuple[str, MutableMapping[str, Any]]:
        if not kwargs:
            return msg, kwargs

        # Separate valid kwargs from extra context data
        extra_data = {}
        valid_kwargs = {}
        for k, v in kwargs.items():
            if k in {"exc_info", "extra", "stack_info", "stacklevel"}:
                valid_kwargs[k] = v
            else:
                extra_data[LOG_RECORD_RESERVED_KEYS.get(k, k)] = v

        # Merge extra data into the 'extra' dict (preserving structured logging)
        if extra_data:
            valid_kwargs.setdefault("extra", {}).update(extra_data)

        return msg, valid_kwargs


def get_logger(module_name: str) -> LoggerAdapter:
    """Get a logger instance for a specific module.

    This function returns a standard Python logger with hierarchical naming,
    wrapped in an adapter for loguru compatibility.
    The logger is automatically configured on first use based on the
    GUARDIAN_LAYER_LOG environment variable.

    Args:
        module_name: The name of the module requesting the logger (typically __name__)

    Returns:
        A LoggerAdapter instance for the module

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing started")
        >>> logger.debug("Detailed information")

    """
    _configure_default()

    # Return a logger with the module name wrapped in our adapter
    # This creates a hierarchy: guardian_layer.core.base inherits
    # from guardian_layer.core and guardian_layer
    base_logger = logging.getLogger(module_name)
    return LoggerAdapter(base_logger, {})


def configure(
    level: str | None = None,
    format: str | None = None,
) -> None:
    """Configure guardian_layer's logging system programmatically.

    This function allows you to override the GUARDIAN_LAYER_LOG environment variable.
    Can be called multiple times to reconfigure logging.

    Args:
        level: Log level or control string:
            - "off"/"false"/"0"/"disabled": Disable logging
            - "error"/"1": ERROR level only
            - "warning"/"2": WARNING and above (default)
            - "info"/"3": INFO and above
            - "debug"/"4": DEBUG and above
            - None: Use WARNING level
        format: Optional custom format string. Uses default if None.

    Example:
        >>> import guardian_layer
        >>> guardian_layer.logger.configure("debug")
        >>> guardian_layer.logger.configure("off")  # Disable logging
        >>> guardian_layer.logger.configure("info")  # Re-enable at INFO level

    """
    global _configured

    # Parse the level setting
    enabled, log_level = _parse_log_setting(level)

    # Get the guardian_layer logger
    logger = logging.getLogger(PROJECT_LOGGER_NAME)

    # Remove any previously configured handlers and close them cleanly.
    for existing_handler in list(logger.handlers):
        logger.removeHandler(existing_handler)
        existing_handler.close()

    # Prevent propagation to avoid duplicate logs
    logger.propagate = False

    if not enabled:
        # Add NullHandler to suppress logs
        logger.addHandler(logging.NullHandler())
        logger.setLevel(DISABLED_LOG_LEVEL)  # Effectively disable
        _configured = True
        return

    # Use provided format or default
    log_format = format or DEFAULT_FORMAT

    # Create and configure handler
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(getattr(logging, log_level))

    # Set formatter
    formatter = logging.Formatter(log_format)
    handler.setFormatter(formatter)

    # Add handler to logger
    logger.addHandler(handler)

    elastic_url = get_elasticsearch_url()
    if elastic_url:
        elastic_handler = AsyncElasticSearchHandler(elastic_url)
        elastic_handler.setLevel(getattr(logging, log_level))
        elastic_handler.setFormatter(logging.Formatter(log_format))
        logger.addHandler(elastic_handler)

    logger.setLevel(getattr(logging, log_level))

    _configured = True


def disable() -> None:
    """Disable all guardian_layer logging.

    This is equivalent to configure("off").
    Useful for suppressing logs in production or testing environments.

    Example:
        >>> import guardian_layer
        >>> guardian_layer.logger.disable()
        >>> # No logs will be output

    """
    configure("off")


def enable(level: str = "INFO") -> None:
    """Re-enable guardian_layer logging after it has been disabled.

    Args:
        level: The log level to enable. Defaults to INFO.

    Example:
        >>> import guardian_layer
        >>> guardian_layer.logger.disable()
        >>> # ... do some work without logs ...
        >>> guardian_layer.logger.enable("debug")
        >>> # Logs are back at DEBUG level

    """
    configure(level)


def is_enabled() -> bool:
    """Check if logging is currently enabled.

    Returns:
        True if logging is enabled, False otherwise

    Example:
        >>> if is_enabled():
        ...     logger.debug("This will be logged")

    """
    return logging.getLogger(PROJECT_LOGGER_NAME).level < DISABLED_LOG_LEVEL


# Export the main functions
__all__ = [
    "get_logger",
    "configure",
    "disable",
    "enable",
    "is_enabled",
]
