"""Write the Triton model repository folder for one model version (#144)."""

import shutil
from pathlib import Path

from guardian_layer.mlops.triton.pipeline.formats import TritonFormat
from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
from guardian_layer.mlops.triton.schema import SourceModel


class RepositoryBuilder:
    """`<model>/config.pbtxt` and `<model>/<version>/model.<ext>` for Triton, with
    the run's meta.json beside the model: deploy moves whole version folders, so
    Flink always reads the thresholds of the version Triton serves (#194)."""

    def __init__(self, renderer: ModelConfigRenderer, meta_file: str) -> None:
        self.renderer = renderer
        self.meta_file = meta_file

    def build(self, source: SourceModel, fmt: TritonFormat, out: Path) -> Path:
        model_dir = out / source.ref.model_name
        version_dir = model_dir / source.ref.version
        version_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.file.path, version_dir / fmt.filename)
        shutil.copyfile(source.meta_path, version_dir / self.meta_file)
        config = self.renderer.build(
            source.ref.model_name, fmt, source.file.num_feature, source.file.num_class
        )
        (model_dir / "config.pbtxt").write_text(
            self.renderer.to_pbtxt(config), encoding="utf-8"
        )
        return model_dir
