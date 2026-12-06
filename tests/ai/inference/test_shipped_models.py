from pathlib import Path

import guardian_layer
from guardian_layer.ai.inference import BaselineModel
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings

_MODELS_BIN = Path(guardian_layer.__file__).parent / "ai" / "models_bin"
DEFAULT_SHORT_MODEL_DIR = (
    _MODELS_BIN / "short_window-20261107T175856Z-1-001" / "short_window"
)
DEFAULT_LONG_MODEL_DIR = (
    _MODELS_BIN / "long_window-20261107T175846Z-1-001" / "long_window" / "24h"
)


def test_shipped_models_read_the_configured_keys():
    # a model left on other columns would skip its trained cleaning (short) or refuse
    # to load (long): the shipped files must follow the configured decoupling (#128)
    settings = get_settings().preprocess
    short = BaselineModel.load(DEFAULT_SHORT_MODEL_DIR)
    long = BaselineModel.load(DEFAULT_LONG_MODEL_DIR)
    assert set(PreProcess().short_keys()) <= set(short.keys)
    assert [k for k in short.keys if k.startswith("n_")] == list(settings.native_keys)
    assert tuple(long.keys) == settings.long_keys
    assert long.method == settings.native_method  # its meta names the decoupling
