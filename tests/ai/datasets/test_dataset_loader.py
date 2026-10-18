import pytest

from guardian_layer.ai.datasets import (
    ArrayOfThings,
    Beijing,
    Bellinge,
    ChicagoBeach,
    DatasetLoader,
    Ett,
    GridFrequency,
    IntelLab,
    Jena,
    Melbourne,
    Nab,
    NoaaTides,
    SensorCommunity,
    TrafficSpeeds,
    UciAirQuality,
    UciHousehold,
    UciLoad,
    UkFlood,
    UkTraffic,
    Usgs,
)

LOADERS = [
    ("intel_lab", IntelLab),
    ("nab", Nab),
    ("array_of_things", ArrayOfThings),
    ("traffic_speeds", TrafficSpeeds),
    ("uk_traffic", UkTraffic),
    ("uk_flood", UkFlood),
    ("usgs", Usgs),
    ("noaa_tides", NoaaTides),
    ("bellinge", Bellinge),
    ("chicago_beach", ChicagoBeach),
    ("grid_frequency", GridFrequency),
    ("ett", Ett),
    ("uci_air_quality", UciAirQuality),
    ("uci_load", UciLoad),
    ("uci_household", UciHousehold),
    ("beijing", Beijing),
    ("jena", Jena),
    ("sensor_community", SensorCommunity),
    ("melbourne", Melbourne),
]


@pytest.mark.parametrize(("source", "loader"), LOADERS)
def test_caller_dispatches_by_name(monkeypatch, source, loader):
    monkeypatch.setattr(loader, "load", lambda self: iter([source]))
    assert list(DatasetLoader().caller(source)) == [source]


def test_unknown_source_raises_at_once():
    # no list(): the error must not wait for iteration
    with pytest.raises(ValueError, match="unknown dataset: skab"):
        DatasetLoader().caller("skab")
