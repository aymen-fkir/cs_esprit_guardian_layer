"""Exporter contract for the exporter registry (#144, PR #177 review)."""

from abc import ABC, abstractmethod

from guardian_layer.mlops.triton.schema import ExportDependencies, TritonExport


class Exporter(ABC):
    """Exports one registered model version; selected by name via ExporterFactory."""

    def __init__(self, deps: ExportDependencies) -> None:
        self.deps = deps

    @abstractmethod
    def export(self, model_name: str, version: str) -> TritonExport:
        """Validate the version in Triton and publish it, or tag it failed."""
