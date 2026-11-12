from guardian_layer.ai.inference import BaselineModel
from guardian_layer.orchestrator import DEFAULT_LONG_MODEL_DIR, DEFAULT_SHORT_MODEL_DIR
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings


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
