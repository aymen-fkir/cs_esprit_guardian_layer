"""Write the Triton model repository folder for one model version (#144)."""

import shutil
from pathlib import Path

from guardian_layer.mlops.triton.pipeline.formats import TritonFormat
from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
from guardian_layer.mlops.triton.schema import SourceModel


class RepositoryBuilder:
    """`<model>/config.pbtxt` and `<model>/<version>/model.<ext>` for Triton."""

    def __init__(self, renderer: ModelConfigRenderer) -> None:
        self.renderer = renderer

    def build(self, source: SourceModel, fmt: TritonFormat, out: Path) -> Path:
        model_dir = out / source.ref.model_name
        version_dir = model_dir / source.ref.version
        version_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.file.path, version_dir / fmt.filename)
        config = self.renderer.build(
            source.ref.model_name, fmt, source.file.num_feature, source.file.num_class
        )
        (model_dir / "config.pbtxt").write_text(
            self.renderer.to_pbtxt(config), encoding="utf-8"
        )
        return model_dir
