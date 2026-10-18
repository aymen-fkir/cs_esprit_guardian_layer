import pytest

from guardian_layer.ai.datasets import ArrayOfThings, DatasetLoader, IntelLab, Nab


@pytest.mark.parametrize(
    ("source", "loader"),
    [("intel_lab", IntelLab), ("nab", Nab), ("array_of_things", ArrayOfThings)],
)
def test_caller_dispatches_by_name(monkeypatch, source, loader):
    monkeypatch.setattr(loader, "load", lambda self: iter([source]))
    assert list(DatasetLoader().caller(source)) == [source]


def test_unknown_source_raises_at_once():
    # no list(): the error must not wait for iteration
    with pytest.raises(ValueError, match="unknown dataset: skab"):
        DatasetLoader().caller("skab")
