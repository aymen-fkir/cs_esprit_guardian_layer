"""Registry of model loaders, keyed by MLflow flavor (PR #177 review).

Mirrors ``DatasetBuilderFactory``: a new model library is one module under
``loaders/`` with ``@LoaderFactory.register("<mlflow flavor>")``.
"""

from collections.abc import Callable
from importlib import import_module
from typing import ClassVar, TypeVar

from guardian_layer.mlops.model_loading.exceptions import UnsupportedFlavorError
from guardian_layer.mlops.model_loading.interface.loader import ModelLoader

L = TypeVar("L", bound=ModelLoader)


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
        import_module("guardian_layer.mlops.model_loading.loaders")

    @classmethod
    def names(cls) -> list[str]:
        cls._discover()
        return sorted(cls.registry)

    @classmethod
    def create(cls, name: str) -> ModelLoader:
        """The loader for flavor ``name``; an unknown flavor cannot be loaded."""
        cls._discover()
        loader_cls = cls.registry.get(name)
        if loader_cls is None:
            raise UnsupportedFlavorError(
                f"no model loader for flavor {name!r} (known: {sorted(cls.registry)})"
            )
        return loader_cls()
