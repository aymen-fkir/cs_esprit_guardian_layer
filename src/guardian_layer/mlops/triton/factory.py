"""Registry of the Triton exporters, by explicit name (#144, PR #177 review).

Mirrors ``DatasetBuilderFactory``: a new export target is one module under
``exporters/`` with ``@ExporterFactory.register``. Model loaders live in
``mlops/model_loading`` (``LoaderFactory``), shared with the comparison gate.
"""

from collections.abc import Callable
from importlib import import_module
from typing import ClassVar, TypeVar

from guardian_layer.mlops.triton.interface.exporter import Exporter
from guardian_layer.mlops.triton.schema import ExportDependencies

E = TypeVar("E", bound=Exporter)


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
