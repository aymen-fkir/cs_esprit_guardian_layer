"""ModelMeta.threshold_for: the rate threshold nearest a window's readings (#194)."""

from __future__ import annotations

from guardian_layer.models.processing import ModelMeta
from guardian_layer.models.sensor import Anomalies


def _meta(
    rates: dict[float, float] | None = None, window_seconds: float | None = 20.0
) -> ModelMeta:
    return ModelMeta(
        "none",
        0.9,
        ("mean",),
        (Anomalies.OUT_OF_RANGE,),
        {1.0: 0.99, 10.0: 0.86} if rates is None else rates,
        window_seconds,
    )


def test_threshold_for_picks_the_nearest_rate() -> None:
    meta = _meta()
    assert meta.threshold_for(20) == 0.99  # 1 reading/s in a 20 s window
    assert meta.threshold_for(200) == 0.86  # 10 readings/s
    assert meta.threshold_for(150) == 0.86  # 7.5/s: nearer 10 than 1 on a log scale
    assert meta.threshold_for(0) == 0.9  # no reading: the single threshold


def test_without_rates_or_window_the_single_threshold_is_used() -> None:
    assert _meta(rates={}).threshold_for(200) == 0.9
    assert _meta(window_seconds=None).threshold_for(200) == 0.9


def test_a_window_length_overrides_the_saved_one() -> None:
    # 20 readings in 2 s = 10/s, although the saved 20 s window says 1/s
    assert _meta().threshold_for(20, window_seconds=2.0) == 0.86
