"""The table runners by their table_runner name."""

from collections.abc import Callable

from research.shared.arrays.exceptions import UnknownRunner
from research.shared.arrays.interface import TableRunner
from research.shared.arrays.reuse import (
    ReuseRunner,
    cached_clean_columns,
    window_starts,
)
from research.shared.arrays.runner import ObjectRunner
from research.shared.arrays.schema import RunnerInputs


def object_runner(inputs: RunnerInputs) -> TableRunner:
    return ObjectRunner(inputs.pool)


def reuse_runner(inputs: RunnerInputs) -> TableRunner:
    """The array runner, building only what the seed's faults changed."""
    return ReuseRunner(
        inputs.table,
        inputs.pool.workers,
        cached_clean_columns(inputs),
        inputs.data.readings.value,
        window_starts(inputs.builder, inputs.data),
    )


RUNNER_REGISTRY: dict[str, Callable[[RunnerInputs], TableRunner]] = {
    "objects": object_runner,
    "arrays": reuse_runner,
}


def make_runner(name: str, inputs: RunnerInputs) -> TableRunner:
    """The runner the table_runner setting names."""
    try:
        build = RUNNER_REGISTRY[name]
    except KeyError:
        raise UnknownRunner(name) from None
    return build(inputs)
