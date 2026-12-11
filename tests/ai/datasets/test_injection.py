import logging

import numpy as np
import pytest

from guardian_layer.ai.datasets.injection import FaultInjector
from guardian_layer.ai.datasets.visibility import is_visible
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import LongPreProcess
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import LongWindowSettings
from guardian_layer.utils.dataset_config import InjectionSettings
from guardian_layer.utils.schema import FaultTargets, SensorScale

RANGE = (-100.0, 100.0)


@pytest.fixture
def injection_log(caplog):
    # the module logger gets caplog's handler directly, and must not also reach it
    # through the root, or every record is captured twice
    name = "guardian_layer.ai.datasets.injection"
    module_logger = logging.getLogger(name)
    propagate = module_logger.propagate
    module_logger.propagate = False
    module_logger.addHandler(caplog.handler)
    caplog.set_level(logging.DEBUG, logger=name)
    yield caplog
    module_logger.removeHandler(caplog.handler)
    module_logger.propagate = propagate


def records(log, level, message):
    return [r for r in log.records if r.levelno == level and r.getMessage() == message]


@pytest.fixture
def injector():
    return FaultInjector()


@pytest.fixture(params=[10, 200])  # 200: a 20 s window of 100 ms readings
def values(request):
    # 0..9 whatever the length: inside RANGE, which fabricated kinds are clipped to
    return np.linspace(0.0, 9.0, request.param)


def fault(injector, values, kind, seed=0, value_range=RANGE, step=0.0):
    # the readings fill one window
    elapsed = np.linspace(0.0, 1.0, len(values))
    return injector.apply_fault(
        values,
        elapsed,
        kind,
        SensorScale(1.0, value_range, step),
        np.random.default_rng(seed),
    )


def test_stuck_freezes_at_the_first_reading(injector, values):
    out = fault(injector, values, "stuck")
    assert np.all(out == values[0])


def test_drift_keeps_growing_past_one_window(injector):
    elapsed = np.linspace(0.0, 3.0, 31)  # three windows long
    out = injector.apply_fault(
        np.zeros(31),
        elapsed,
        "drift",
        SensorScale(1.0, RANGE),
        np.random.default_rng(0),
    )
    per_window = np.abs(out[[10, 20, 30]] - out[[0, 10, 20]])
    assert np.allclose(per_window, per_window[0])
    assert 3 <= per_window[0] <= 6


@pytest.mark.parametrize("kind", ["drift", "noise", "oscillation", "spoof"])
def test_a_faulted_value_is_a_multiple_of_the_sensor_step(injector, kind):
    values = np.array([20.0, 20.5, 21.0, 20.5, 22.0, 23.5, 20.0, 20.5, 21.0, 21.0])
    out = fault(injector, values, kind, step=0.5)
    assert not np.array_equal(out, values)
    assert np.array_equal(out, np.round(out * 2) / 2)


def test_rounding_leaves_the_readings_the_fault_did_not_change(injector):
    values = np.array([0.1, 0.2, 0.3, 0.1, 0.7, 0.9, 0.2, 0.4, 0.1, 0.3])
    out = fault(injector, values, "spike", step=0.1)
    moved = out != values
    assert 1 <= moved.sum() <= 3
    # exactly the decimals a source would send, not 5.300000000000001
    assert np.array_equal(out, np.round(out, 1))


@pytest.mark.parametrize("seed", range(5))
def test_spike_moves_one_to_three_readings_by_five_to_ten_spreads(
    injector, values, seed
):
    delta = fault(injector, values, "spike", seed) - values
    moved = delta[delta != 0]
    assert 1 <= len(moved) <= 3
    assert len(set(np.sign(moved))) == 1
    assert np.all((np.abs(moved) >= 5) & (np.abs(moved) <= 10))


@pytest.mark.parametrize("seed", range(5))
def test_drift_grows_from_zero_to_three_to_six_spreads(injector, values, seed):
    delta = fault(injector, values, "drift", seed) - values
    assert delta[0] == 0
    assert np.all(np.diff(np.abs(delta)) >= 0)
    assert 3 <= abs(delta[-1]) <= 6


def test_noise_changes_values_and_keeps_the_length(injector, values):
    out = fault(injector, values, "noise")
    assert len(out) == len(values)
    assert not np.array_equal(out, values)


@pytest.mark.parametrize("seed", range(5))
def test_oscillation_stays_within_four_spreads(injector, values, seed):
    delta = fault(injector, values, "oscillation", seed) - values
    assert np.abs(delta).max() <= 4
    assert not np.allclose(delta, delta[0])


@pytest.mark.parametrize("seed", range(5))
def test_spoof_shifts_the_whole_window_by_three_to_six_spreads(injector, values, seed):
    delta = fault(injector, values, "spoof", seed) - values
    assert np.allclose(delta, delta[0])
    assert 3 <= abs(delta[0]) <= 6


def test_ramp_is_a_straight_line(injector, values):
    out = fault(injector, values, "ramp")
    assert np.allclose(np.diff(out, 2), 0)


@pytest.mark.parametrize("seed", range(5))
def test_pattern_repeats_two_to_four_values(injector, values, seed):
    out = fault(injector, values, "pattern", seed)
    assert any(np.allclose(out[p:], out[:-p]) for p in (2, 3, 4))


@pytest.mark.parametrize("kind", ["sine", "uniform", "ramp", "pattern"])
def test_sine_and_uniform_stay_in_range(injector, values, kind):
    out = fault(injector, values, kind, value_range=(0.0, 5.0))
    assert out.min() >= 0.0
    assert out.max() <= 5.0


def test_unknown_kind_raises(injector, values):
    with pytest.raises(ValueError, match="bogus"):
        fault(injector, values, "bogus")


def targets_of(values, size=10, spread=1.0, step=0.0, train=None, runs=None):
    """Windows of ``size`` readings, one a second; ``runs``: the run of each window
    (default one run), a fault never goes from one to the next."""
    count = len(values) // size
    runs = np.zeros(count, dtype=int) if runs is None else np.asarray(runs)
    following = np.arange(1, count + 1)
    following[-1] = -1
    following[:-1][np.diff(runs) != 0] = -1
    return FaultTargets(
        source="src",
        rows=[np.arange(i * size, (i + 1) * size) for i in range(count)],
        following=following,
        train=np.ones(count, dtype=bool) if train is None else np.asarray(train),
        spread=np.full(count, spread),
        step=np.full(count, step),
        ranges=[RANGE] * count,
        seconds=np.arange(len(values), dtype=float),
        window_seconds=float(size),
    )


def run_inject(injector, values, kinds, seed=0, **targets):
    return injector.inject(
        values, targets_of(values, **targets), np.random.default_rng(seed), kinds
    )


def walk(count, seed=9):
    return np.random.default_rng(seed).normal(size=count)


def injecting(**changes):
    return FaultInjector(InjectionSettings.model_validate(changes))


def test_inject_faults_the_configured_share():
    values = walk(500)
    original = values.copy()
    out = run_inject(injecting(inject_share=0.1), values, ("spoof",))
    assert sum(kind != "" for kind in out.kinds) == 5
    for target, kind in enumerate(out.kinds):
        if kind == "":
            rows = slice(target * 10, target * 10 + 10)
            assert np.array_equal(out.values[rows], values[rows])
    assert np.array_equal(values, original)


def test_the_share_is_split_equally_between_the_kinds_on_each_side_of_the_cut():
    train = np.arange(400) < 300
    kinds = ("spike", "oscillation", "spoof", "ramp")
    out = run_inject(
        injecting(inject_share=0.2, durations={}), walk(4000), kinds, train=train
    )
    applied = np.array(out.kinds)
    for side, each in ((train, 15), (~train, 5)):
        assert [int((applied[side] == kind).sum()) for kind in kinds] == [each] * 4


def test_a_fault_spans_several_windows():
    # 100 windows of 10 s; a fault lasts 35 s, so it touches 4 or 5 windows
    out = run_inject(
        injecting(inject_share=0.05, durations={"stuck": (35, 35)}),
        walk(1000),
        ("stuck",),
    )
    faulted = np.flatnonzero(out.kinds)
    assert len(faulted) >= 3
    values = out.values[np.ravel([np.arange(i * 10, i * 10 + 10) for i in faulted])]
    assert longest_run(values) >= 30


def longest_run(values):
    best = run = 1
    for before, after in zip(values[:-1], values[1:], strict=True):
        run = run + 1 if before == after else 1
        best = max(best, run)
    return best


def test_a_fault_starts_at_any_reading():
    starts = set()
    for seed in range(30):
        values = walk(1000)
        out = run_inject(
            injecting(inject_share=0.02, durations={"stuck": (30, 30)}),
            values,
            ("stuck",),
            seed,
        )
        # the frozen first reading keeps its value: the next one is the first changed
        starts.add(int(np.flatnonzero(out.values != values)[0] - 1) % 10)
    assert len(starts) >= 5


@pytest.mark.parametrize("seed", range(10))
def test_a_fault_stays_inside_its_run(seed):
    values = walk(400)
    runs = np.arange(40) // 4  # runs of 4 windows
    out = run_inject(
        injecting(inject_share=0.1, durations={"stuck": (1000, 1000)}),
        values,
        ("stuck",),
        seed,
        runs=runs,
    )
    changed = out.values != values
    for run in np.unique(runs[np.flatnonzero(changed) // 10]):
        # each run that is faulted holds one value: the fault came from inside it
        own = out.values[run * 40 : run * 40 + 40][changed[run * 40 : run * 40 + 40]]
        assert set(own) <= set(values[run * 40 : run * 40 + 40])


def test_a_fault_never_takes_more_windows_than_its_kinds_share():
    out = run_inject(
        injecting(inject_share=0.05, durations={"stuck": (1000, 1000)}),
        walk(1000),
        ("stuck",),
    )
    assert sum(kind == "stuck" for kind in out.kinds) == 5


@pytest.mark.parametrize("seed", range(5))
def test_every_label_passes_its_visibility_check(seed):
    injector = injecting(inject_share=0.5)
    settings = injector.settings
    values = np.round(walk(4000, seed), 1)
    values[1000:1200] = 0.0  # a flat stretch: a stuck fault there is invisible
    kinds = (*settings.fault_kinds, *settings.fabricated_kinds)
    out = run_inject(injector, values, kinds, seed, step=0.1)
    assert set(out.kinds) - {""} == set(kinds)
    for target, kind in enumerate(out.kinds):
        rows = slice(target * 10, target * 10 + 10)
        if kind:
            assert not out.excluded[target]
            assert is_visible(
                kind, values[rows], out.values[rows], 1.0, settings.visibility
            )
        elif not out.excluded[target]:
            assert np.array_equal(out.values[rows], values[rows])


def test_a_window_whose_part_of_the_fault_is_invisible_is_excluded():
    # one fault over all three windows; the middle one is flat, at the frozen value
    values = np.concatenate([walk(10), np.zeros(10), walk(10, 3)])
    values[0] = 0.0
    found = False
    for seed in range(200):
        out = run_inject(
            injecting(inject_share=1.0, durations={"stuck": (1000, 1000)}),
            values,
            ("stuck",),
            seed,
        )
        if out.kinds == ["stuck", "", "stuck"]:
            found = True
            assert out.excluded.tolist() == [False, True, False]
    assert found


def test_a_fault_nobody_can_see_is_undone():
    values = np.full(10, 3.0)
    out = run_inject(injecting(inject_share=1.0), values, ("stuck",))
    assert out.kinds == [""]
    assert not out.excluded.any()
    assert np.array_equal(out.values, values)


def test_same_seed_same_injection():
    injector = injecting(inject_share=0.5)
    kinds = injector.settings.fault_kinds
    a = run_inject(injector, walk(400), kinds, seed=3)
    b = run_inject(injector, walk(400), kinds, seed=3)
    c = run_inject(injector, walk(400), kinds, seed=4)
    assert np.array_equal(a.values, b.values)
    assert a.kinds == b.kinds
    assert not np.array_equal(a.values, c.values)


def test_spreads_skip_short_and_flat_windows(injector):
    short_and_flat = [[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0], [1.0, 9.0]]
    windows = {"t": [np.array(w) for w in short_and_flat]}
    assert injector.within_window_spreads(windows, min_samples=4)["t"] == pytest.approx(
        np.std([1.0, 2.0, 3.0, 4.0])
    )
    for value in (5.0, 0.1):  # the std of twenty 0.1 is 1e-17, only rounding
        flat = {"t": [np.full(20, value)]}
        assert injector.within_window_spreads(flat, min_samples=4) == {"t": 0.0}


# These pin the draw order (what is drawn, in which order), so a seed keeps its
# dataset: a refactor that reorders a draw changes these values.
GOLDEN = {
    "stuck": [0.0] * 12,
    "spike": [
        0.0,
        1.0,
        2.0,
        8.0826381776,
        4.0,
        10.0826381776,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        11.0,
    ],  # fmt: skip
    "drift": [
        0.0,
        1.3463054674,
        2.6926109348,
        4.0389164022,
        5.3852218696,
        6.731527337,
        8.0778328043,
        9.4241382717,
        10.7704437391,
        12.1167492065,
        13.4630546739,
        14.8093601413,
    ],  # fmt: skip
    "noise": [
        0.985977695,
        1.1615014329,
        1.1752976671,
        3.5567021381,
        6.007603819,
        6.4581006846,
        4.9165479309,
        5.0517907286,
        7.0404231994,
        9.0636243797,
        6.4204444012,
        10.663154168,
    ],  # fmt: skip
    "oscillation": [
        0.517635913,
        3.0271407243,
        2.8104654621,
        1.5038437712,
        2.2093129277,
        5.3229698118,
        8.0022839516,
        7.9888464019,
        6.6455685879,
        7.1237844089,
        10.1252101367,
        12.9582482555,
    ],  # fmt: skip
    "spoof": [
        3.8093601413,
        4.8093601413,
        5.8093601413,
        6.8093601413,
        7.8093601413,
        8.8093601413,
        9.8093601413,
        10.8093601413,
        11.8093601413,
        12.8093601413,
        13.8093601413,
        14.8093601413,
    ],  # fmt: skip
    "sine": [
        6.017635913,
        7.5271407243,
        6.3104654621,
        4.0038437712,
        3.7093129277,
        5.8229698118,
        7.5022839516,
        6.4888464019,
        4.1455685879,
        3.6237844089,
        5.6252101367,
        7.4582482555,
    ],  # fmt: skip
    "ramp": [
        3.5953199294,
        3.9416253967,
        4.2879308641,
        4.6342363315,
        4.9805417989,
        5.3268472663,
        5.6731527337,
        6.0194582011,
        6.3657636685,
        6.7120691359,
        7.0583746033,
        7.4046800706,
    ],  # fmt: skip
    "pattern": [
        4.1187202826,
        2.7458411436,
        2.5991658132,
        4.1187202826,
        2.7458411436,
        2.5991658132,
        4.1187202826,
        2.7458411436,
        2.5991658132,
        4.1187202826,
        2.7458411436,
        2.5991658132,
    ],  # fmt: skip
    "uniform": [
        -46.0426572472,
        -91.8052952128,
        -96.6944728943,
        62.6540478401,
        82.5511154555,
        21.3271551534,
        45.8993121968,
        8.7249982931,
        87.0144847576,
        63.1707108243,
        -99.452299966,
        71.4808553175,
    ],  # fmt: skip
}


@pytest.mark.parametrize("kind", GOLDEN)
def test_each_fault_gives_the_golden_values(injector, kind):
    out = fault(injector, np.arange(12.0), kind)
    np.testing.assert_allclose(out, GOLDEN[kind], rtol=0, atol=1e-9)


def test_inject_gives_the_golden_kinds():
    injector = injecting(inject_share=0.5)
    kinds = (*injector.settings.fault_kinds, *injector.settings.fabricated_kinds)
    assert len(kinds) == 10
    out = run_inject(injector, walk(200), kinds)
    assert out.kinds == [
        "", "oscillation", "spike", "pattern", "", "", "drift", "noise", "", "uniform",
        "", "sine", "", "", "", "spoof", "ramp", "", "stuck", "",
    ]  # fmt: skip


def test_inject_without_kinds_leaves_everything():
    values = walk(20)
    out = run_inject(injecting(inject_share=1.0), values, ())
    assert out.kinds == ["", ""]
    assert np.array_equal(out.values, values)


def test_inject_logs_the_counts(injection_log):
    out = run_inject(injecting(inject_share=0.1), walk(1000), ("stuck", "ramp"))
    [record] = records(injection_log, logging.INFO, "Injected faults")
    assert record.source == "src"
    assert record.targets == 100
    assert record.wanted == 10
    assert record.faulted == sum(kind != "" for kind in out.kinds)
    assert record.excluded == int(out.excluded.sum())
    assert record.per_kind == {"stuck": 5, "ramp": 5}
    assert type(record.faulted) is int


def test_a_kind_below_its_share_is_logged(injection_log):
    run_inject(injecting(inject_share=1.0), np.full(10, 3.0), ("stuck",))
    [record] = records(injection_log, logging.WARNING, "Faults below their share")
    assert record.source == "src"
    assert record.missing == {"stuck": 1}


def test_inject_with_no_share_logs_zero_counts(injection_log):
    values = walk(20)
    out = run_inject(injecting(inject_share=0.0), values, ("spoof",))
    [record] = records(injection_log, logging.INFO, "Injected faults")
    assert record.wanted == record.faulted == record.excluded == 0
    assert record.per_kind == {}
    assert not records(injection_log, logging.WARNING, "Faults below their share")
    assert np.array_equal(out.values, values)


def test_inject_without_kinds_logs_nothing(injection_log):
    run_inject(injecting(inject_share=1.0), walk(20), ())
    assert not records(injection_log, logging.INFO, "Injected faults")


def test_flat_types_warn_about_their_spread(injection_log, injector):
    windows = {
        "flat": [np.full(4, 5.0)],
        "usable": [np.array([1.0, 2.0, 3.0, 4.0])],
    }
    injector.within_window_spreads(windows, min_samples=4)
    [warning] = records(
        injection_log,
        logging.WARNING,
        "Types without a spread: their spread-sized faults change nothing",
    )
    assert warning.types == ["flat"]


@pytest.mark.parametrize("kind", ["sine", "pattern"])
def test_long_sine_and_pattern_survive_five_minute_averaging(kind):
    # 24 h of a 24 s sensor (AoT): 3,600 readings, 288 five-minute buckets
    period = 24.0
    times = np.arange(3600, dtype=np.float64) * period
    values = walk(len(times), seed=4)
    targets = FaultTargets(
        source="array_of_things",
        rows=[np.arange(len(times))],
        following=np.array([-1]),
        train=np.array([True]),
        spread=np.array([1.0]),
        step=np.array([0.0]),
        ranges=[RANGE],
        seconds=times,
        window_seconds=86400.0,
        slot_seconds=period,
    )
    plain = injecting(inject_share=1.0, step_seconds=None).inject(
        values, targets, np.random.default_rng(0), (kind,)
    )
    out = injecting(inject_share=1.0, step_seconds=300.0).inject(
        values, targets, np.random.default_rng(0), (kind,)
    )
    assert out.kinds == [kind]
    lp = LongPreProcess(PreProcess(), Decompose(), LongWindowSettings())
    _, plain_grid, _ = lp.time_grid(times, plain.values)
    _, grid, filled = lp.time_grid(times, out.values)
    assert filled == 289  # bucket 0 centred on t=0, bucket 288 holds t=86,376 s
    # unscaled fake averages away; grid-stepped fake keeps nearly all its amplitude
    assert float(plain_grid.std()) < 0.25 * float(plain.values.std())
    assert float(grid.std()) >= 0.85 * float(out.values.std())


@pytest.mark.parametrize("kind", ["sine", "pattern", "uniform"])
def test_step_seconds_leaves_slow_sensors_unchanged(kind):
    period = 900.0  # 15 min: slower than the 300 s grid
    times = np.arange(96, dtype=np.float64) * period
    values = walk(len(times), seed=5)
    targets = FaultTargets(
        source="uci_load",
        rows=[np.arange(len(times))],
        following=np.array([-1]),
        train=np.array([True]),
        spread=np.array([1.0]),
        step=np.array([0.0]),
        ranges=[RANGE],
        seconds=times,
        window_seconds=86400.0,
        slot_seconds=period,
    )
    plain = injecting(inject_share=1.0, step_seconds=None).inject(
        values, targets, np.random.default_rng(1), (kind,)
    )
    stepped = injecting(inject_share=1.0, step_seconds=300.0).inject(
        values, targets, np.random.default_rng(1), (kind,)
    )
    np.testing.assert_array_equal(stepped.values, plain.values)


def test_step_seconds_leaves_uniform_on_fast_sensors_unchanged():
    period = 24.0
    times = np.arange(3600, dtype=np.float64) * period
    values = walk(len(times), seed=6)
    targets = FaultTargets(
        source="array_of_things",
        rows=[np.arange(len(times))],
        following=np.array([-1]),
        train=np.array([True]),
        spread=np.array([1.0]),
        step=np.array([0.0]),
        ranges=[RANGE],
        seconds=times,
        window_seconds=86400.0,
        slot_seconds=period,
    )
    plain = injecting(inject_share=1.0, step_seconds=None).inject(
        values, targets, np.random.default_rng(2), ("uniform",)
    )
    stepped = injecting(inject_share=1.0, step_seconds=300.0).inject(
        values, targets, np.random.default_rng(2), ("uniform",)
    )
    np.testing.assert_array_equal(stepped.values, plain.values)
