"""Compatibility wrapper for the centralized guardian logger."""

from guardian_layer.utils.logger import (
    AsyncElasticSearchHandler,
    configure,
    disable,
    enable,
    get_elasticsearch_url,
    get_logger,
    is_enabled,
)

__all__ = [
    "AsyncElasticSearchHandler",
    "configure",
    "disable",
    "enable",
    "get_elasticsearch_url",
    "get_logger",
    "is_enabled",
]
