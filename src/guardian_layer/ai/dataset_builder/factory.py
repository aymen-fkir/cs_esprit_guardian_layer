"""Registry of dataset builders by explicit builder name."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from importlib import import_module
from typing import TYPE_CHECKING, ClassVar, Protocol, TypeVar

from sqlalchemy import Engine

from guardian_layer.ai.dataset_builder.labeling import Labeler
from guardian_layer.ai.dataset_builder.storage_upload import Uploader

if TYPE_CHECKING:
    from guardian_layer.ai.dataset_builder.builder import Horizon
    from guardian_layer.ai.dataset_builder.schema import DatasetBuildResult


class DatasetBuilder(Protocol):
    """Class-based builder contract used by the dataset builder registry."""

    def build(
        self,
        horizon: Horizon,
        end_time: datetime,
        *,
        engine: Engine,
        uploader: Uploader,
        labeler: Labeler | None = None,
        register_schema: bool = True,
    ) -> DatasetBuildResult:
        ...


T = TypeVar("T", bound=DatasetBuilder)


class DatasetBuilderFactory:
    """Decorator-driven registry and factory for dataset builders."""

    registry: ClassVar[dict[str, type[DatasetBuilder]]] = {}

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

    @classmethod
    def create(cls, name: str) -> DatasetBuilder:
        cls._discover()
        builder_cls = cls.registry.get(name)
        if builder_cls is None:
            raise ValueError(
                f"unknown dataset builder: {name} (known: {sorted(cls.registry)})"
            )
        return builder_cls()
