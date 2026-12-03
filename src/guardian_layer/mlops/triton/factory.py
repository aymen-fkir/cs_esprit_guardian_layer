"""Registries of the Triton export, by explicit name (#144, PR #177 review).

Mirrors ``DatasetBuilderFactory``: a new model library is one module under
``loaders/`` with ``@LoaderFactory.register("<mlflow flavor>")``; a new export
target is one module under ``exporters/`` with ``@ExporterFactory.register``.
"""

from collections.abc import Callable
from importlib import import_module
from typing import ClassVar, TypeVar

from guardian_layer.mlops.triton.exceptions import UnsupportedFlavorError
from guardian_layer.mlops.triton.interface.exporter import Exporter
from guardian_layer.mlops.triton.interface.loader import ModelLoader
from guardian_layer.mlops.triton.schema import ExportDependencies

L = TypeVar("L", bound=ModelLoader)
E = TypeVar("E", bound=Exporter)


class LoaderFactory:
    """Decorator-driven registry of model loaders, keyed by MLflow flavor."""

    registry: ClassVar[dict[str, type[ModelLoader]]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[L]], type[L]]:
        """Register a loader class for the MLflow flavor ``name``."""

        def add(loader: type[L]) -> type[L]:
            taken = cls.registry.get(name)
            if taken is not None and (taken.__module__, taken.__qualname__) != (
                loader.__module__,
                loader.__qualname__,
            ):
                raise ValueError(f"model loader already registered: {name}")
            cls.registry[name] = loader
            return loader

        return add

    @classmethod
    def _discover(cls) -> None:
        # Loader modules import this one to register themselves.
        import_module("guardian_layer.mlops.triton.loaders")

    @classmethod
    def names(cls) -> list[str]:
        cls._discover()
        return sorted(cls.registry)

    @classmethod
    def create(cls, name: str) -> ModelLoader:
        """The loader for flavor ``name``; an unknown flavor cannot be exported."""
        cls._discover()
        loader_cls = cls.registry.get(name)
        if loader_cls is None:
            raise UnsupportedFlavorError(
                f"no model loader for flavor {name!r} (known: {sorted(cls.registry)})"
            )
        return loader_cls()


class ExporterFactory:
    """Decorator-driven registry of exporters, built with the export's steps."""

    registry: ClassVar[dict[str, type[Exporter]]] = {}

    def __init__(self, deps: ExportDependencies) -> None:
        self.deps = deps

    @classmethod
    def register(cls, name: str) -> Callable[[type[E]], type[E]]:
        """Register an exporter class under ``name``."""

        def add(exporter: type[E]) -> type[E]:
            taken = cls.registry.get(name)
            if taken is not None and (taken.__module__, taken.__qualname__) != (
                exporter.__module__,
                exporter.__qualname__,
            ):
                raise ValueError(f"exporter already registered: {name}")
            cls.registry[name] = exporter
            return exporter

        return add

    @classmethod
    def _discover(cls) -> None:
        # Exporter modules import this one to register themselves.
        import_module("guardian_layer.mlops.triton.exporters")

    @classmethod
    def names(cls) -> list[str]:
        cls._discover()
        return sorted(cls.registry)

    def create(self, name: str) -> Exporter:
        """The named exporter, built with this factory's steps."""
        self._discover()
        exporter_cls = self.registry.get(name)
        if exporter_cls is None:
            raise ValueError(
                f"unknown exporter: {name} (known: {sorted(self.registry)})"
            )
        return exporter_cls(self.deps)
