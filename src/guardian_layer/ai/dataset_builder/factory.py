"""Registry of dataset builders by explicit builder name."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING, ClassVar, TypeVar

from guardian_layer.ai.dataset_builder.interface.builder import DatasetBuilder

if TYPE_CHECKING:
    from guardian_layer.ai.dataset_builder.pipeline.service import DatasetBuildService

T = TypeVar("T", bound=DatasetBuilder)


class DatasetBuilderFactory:
    """Decorator-driven registry and factory for dataset builders.

    Mirrors ``DatasetFactory`` / ``TransformerFactory``: a new builder is one
    module under ``builders/`` with ``@DatasetBuilderFactory.register("<name>")``.
    """

    registry: ClassVar[dict[str, type[DatasetBuilder]]] = {}

    def __init__(self, service: DatasetBuildService) -> None:
        self.service = service

    @classmethod
    def register(cls, name: str) -> Callable[[type[T]], type[T]]:
        """Register a builder class under ``name``."""

        def add(builder: type[T]) -> type[T]:
            taken = cls.registry.get(name)
            if taken is not None and (taken.__module__, taken.__qualname__) != (
                builder.__module__,
                builder.__qualname__,
            ):
                raise ValueError(f"dataset builder already registered: {name}")
            cls.registry[name] = builder
            return builder

        return add

    @classmethod
    def _discover(cls) -> None:
        # Builder modules import this one to register themselves.
        import_module("guardian_layer.ai.dataset_builder.builders")

    @classmethod
    def names(cls) -> list[str]:
        cls._discover()
        return sorted(cls.registry)

    def create(self, name: str) -> DatasetBuilder:
        """The named builder, built with this factory's service."""
        self._discover()
        builder_cls = self.registry.get(name)
        if builder_cls is None:
            raise ValueError(
                f"unknown dataset builder: {name} (known: {sorted(self.registry)})"
            )
        return builder_cls(self.service)
