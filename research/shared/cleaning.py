"""Noise cleaning and the Kalman tuning of both models (#66), moved out of the
notebook (#134).

Sections 10 and 11 of the old notebook: ``clean_main`` compares section 10's filters
(they live in ``short_window``, which section 8 needs) against no cleaning on the
short-window model; ``kalman_main`` tunes the short model's Kalman setup.
``long_cleaning`` holds section 12, the long model's.
"""

import json
import math
from collections.abc import Callable
from functools import partial
from time import perf_counter
from typing import Any

import numpy as np

from guardian_layer.ai.inference import BaselineModel
from guardian_layer.pipelines.denoise import kalman as kalman_clean
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import (
    KALMAN_MODES,
    KALMAN_NOISES,
    KalmanSettings,
    PreprocessSettings,
    get_settings,
)
from guardian_layer.utils.schema import (
    BoolArray,
    CleanContext,
    FloatArray,
    Sensor,
    WindowDataset,
)
from research.shared.evaluation import Metrics
from research.shared.optimization import (
    Runs,
    add_run,
    class_index,
    default_classes,
    late_windows,
)
from research.shared.report import frame_rows, markdown_table, mean_sd, mean_sd_frame
from research.shared.settings import get_research_settings
from research.shared.short_scoring import (
    mean_metrics,
    merge_runs,
    score_variant,
    short_fit,
    short_report,
    unseen_source_reports,
)
from research.shared.short_window import (
    CLEAN_REGISTRY,
    CleanHandler,
    ShortTables,
    cached_short_tables,
    kalman_process_ratio,
    latency_window,
    select,
    select_tables,
    short_kinds,
    short_model_keys,
    short_train,
    short_usable,
    test_rows,
)

ScoredSetups = dict[str, tuple[KalmanSettings, list[Metrics]]]


def model_kinds() -> tuple[str, ...]:
    """The kinds the short model learns: spoof belongs to the static check."""
    return tuple(kind for kind in short_kinds() if kind != "spoof")


def tuned_kalman(values: FloatArray) -> FloatArray:
    """The pipeline's Kalman cleaning with the shipped setup (preprocess.kalman,
    section 11's pick)."""
    preprocess = get_settings().preprocess
    return kalman_clean(CleanContext(values, preprocess.kalman, preprocess.min_samples))


def clean_rows() -> dict[str, str | None]:
    """Row name -> the clean argument of its tables (None: the default preprocess).
    The shipped setup's row (tuned_row) reads the default preprocess tables, built
    and cached by section 11."""
    tuned_row = get_research_settings().cleaning.tuned_row
    return {name: name for name in CLEAN_REGISTRY} | {tuned_row: None}


def row_filters() -> dict[str, CleanHandler]:
    """Row name -> its filter, for the latency."""
    return CLEAN_REGISTRY | {get_research_settings().cleaning.tuned_row: tuned_kalman}


def seed_mean_sd(rows: list[Metrics], metric: str) -> tuple[float, float]:
    """The metric's mean and sample sd over the seeds (sd 0 for one seed), as
    mean_sd computes them."""
    values = np.array([row[metric] for row in rows])
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def keeps_cleaning(runs: Runs, clean: str) -> bool:
    """The #66 keep rule, ``clean`` against "none" on each grid source's test 1:
    false alarms drop by more than max(none's sd, false_alarm_floor), and no kind's
    recall drops by more than max(none's sd, recall_floor)."""
    settings = get_research_settings()
    for source in settings.short_window.short_sources:
        table = runs[f"Test 1, {source}"]
        reference, sd = seed_mean_sd(table["none"], "false_alarms")
        mean, _ = seed_mean_sd(table[clean], "false_alarms")
        if mean >= reference - max(sd, settings.recheck.false_alarm_floor):
            return False
        for kind in model_kinds():
            reference, sd = seed_mean_sd(table["none"], f"recall_{kind}")
            mean, _ = seed_mean_sd(table[clean], f"recall_{kind}")
            if mean < reference - max(sd, settings.recheck.recall_floor):
                return False
    return True


def filter_rank(
    runs: Runs, latency: dict[str, Metrics], clean: str
) -> tuple[float, float]:
    """Mean false alarms over both grid sources' test 1, then the filter's p50 time:
    lower is better."""
    alarms = [
        seed_mean_sd(runs[f"Test 1, {source}"][clean], "false_alarms")[0]
        for source in get_research_settings().short_window.short_sources
    ]
    return float(np.mean(alarms)), latency[clean]["p50_ms"]


def pick_filter(runs: Runs, latency: dict[str, Metrics]) -> str | None:
    """The passing filter with the fewest false alarms (ties: the faster), or None."""
    passing = [
        name for name in CLEAN_REGISTRY if name != "none" and keeps_cleaning(runs, name)
    ]
    if not passing:
        return None
    return min(passing, key=partial(filter_rank, runs, latency))


def threshold_for_alarms(normal_scores: FloatArray, share: float) -> float:
    """The threshold above which at most ``share`` of these normal windows score, so
    filters are compared at one false-alarm rate (their own re-picked thresholds
    flag different shares)."""
    allowed = int(share * len(normal_scores))
    ranked = np.sort(normal_scores)[::-1]
    return float(ranked[allowed]) if allowed < len(ranked) else -math.inf


def clean_seed(
    injection_seed: int, clean: str | None, alarms: dict[str, float] | None = None
) -> tuple[Runs, BaselineModel, ShortTables]:
    """Section 8's short-window model with the filter ``clean`` (None: the default
    preprocess cleaning, rows named tuned_row): fitted and its
    thresholds picked as short_seed does, scored at the threshold of each test
    source's rate (tests 1 and 3, rows named ``clean``), and with each source held out
    of training ("Unseen source"). ``alarms``: per grid source, a false-alarm share
    test 1 is also scored at (rows under matched_title). Also the model and its
    tables."""
    settings = get_research_settings()
    if alarms is None:
        alarms = {}
    keys = short_model_keys()
    tables = select_tables(cached_short_tables(injection_seed, clean), keys)
    name = settings.cleaning.tuned_row if clean is None else clean
    data = tables.train
    train = short_train(data)
    short, thresholds, _ = short_fit(data, train, keys=keys)
    runs: Runs = {}
    for title, (d, rows) in test_rows(tables).items():
        source = title.split(", ")[1]  # "Test 1, grid_frequency" -> grid_frequency
        threshold = short.rate_thresholds.get(
            settings.short_window.source_rate[source], short.threshold
        )
        add_run(runs, title, name, short_report(short, d, rows, threshold))
    tests = test_rows(tables)
    for source, share in alarms.items():
        d, rows = tests[f"Test 1, {source}"]
        normal = rows & (class_index(d, default_classes()) == 0)
        threshold = threshold_for_alarms(short.score(d.features[normal]), share)
        report = short_report(short, d, rows, threshold)
        add_run(runs, settings.recheck.matched_title.format(source), name, report)
    for held_out, metrics in unseen_source_reports(
        tables, train, short, thresholds
    ).items():
        add_run(runs, "Unseen source", f"{name} / {held_out}", metrics)
    return runs, short, tables


def false_alarm_profile(
    model: BaselineModel, tables: ShortTables
) -> dict[str, Metrics]:
    """What the model's false alarms look like: per grid source, the median of each
    noise-texture column (noise_keys) on the clean test windows it flags at the
    threshold of the source's rate, on those it does not flag, and on the injected
    noise windows. If the flagged clean windows are not the noisier ones, a filter has
    nothing to remove there."""
    settings = get_research_settings()
    noise_keys = settings.recheck.noise_keys
    data = tables.train
    test = ~data.train & short_usable(data)
    columns = [model.keys.index(key) for key in noise_keys]
    profile = {}
    for source in settings.short_window.short_sources:
        rows = test & (data.dataset == source)
        threshold = model.rate_thresholds.get(
            settings.short_window.source_rate[source], model.threshold
        )
        flagged = np.zeros(len(rows), dtype=bool)
        flagged[rows] = model.score(data.features[rows]) > threshold
        clean = rows & (data.kind == "")
        groups = {
            "flagged clean": clean & flagged,
            "unflagged clean": clean & ~flagged,
            "injected noise": rows & (data.kind == "noise"),
        }
        for name, chosen in groups.items():
            values = data.features[chosen][:, columns]
            medians = (
                np.median(values, axis=0)
                if chosen.any()
                else np.full(len(columns), np.nan)
            )
            profile[f"{source}: {name}"] = {"windows": float(chosen.sum())} | dict(
                zip(noise_keys, medians.tolist(), strict=True)
            )
    return profile


def filter_latency(clean: str) -> Metrics:
    """The filter's own time on one live-sized window (latency_window: twin_sensors
    sensors x 200 readings); every sensor's raw series is built before the clock
    starts."""
    evaluation = get_research_settings().evaluation
    preprocessor = PreProcess()
    unique, _ = preprocessor.deduplicate(preprocessor.finite(latency_window()))
    by_sensor: dict[str, list[Sensor]] = {}
    for reading in unique:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)
    series = [
        preprocessor.sensor_series(readings)[1] for readings in by_sensor.values()
    ]
    handler = row_filters()[clean]
    seconds = []
    for run in range(evaluation.warmup + evaluation.repeats):
        started = perf_counter()
        for raw in series:
            handler(raw)
        if run >= evaluation.warmup:
            seconds.append(perf_counter() - started)
    return {
        "p50_ms": 1000 * float(np.percentile(seconds, 50)),
        "p99_ms": 1000 * float(np.percentile(seconds, 99)),
    }


def clean_main() -> None:
    """Every filter on every injection seed (test 1 also at the baseline's false
    alarms), the baseline's false-alarm profile, the
    filters' latency, the keep rule and the pick; prints the tables (mean ± sd over
    the seeds). Saves no model."""
    settings = get_research_settings()
    rows_of = clean_rows()
    started = perf_counter()
    runs = clean_score(rows_of, settings.common.injection_seeds)
    latency = {row: filter_latency(row) for row in rows_of}
    run_settings = {
        "filters": list(rows_of),
        "tuned_kalman": get_settings().preprocess.kalman.model_dump(),
        "clean_window": settings.cleaning.clean_window,
        "ema_alpha": settings.cleaning.ema_alpha,
        "kalman_process_ratio": kalman_process_ratio(),
        "injection_seeds": settings.common.injection_seeds,
        "recall_floor": settings.recheck.recall_floor,
        "false_alarm_floor": settings.recheck.false_alarm_floor,
        "seconds": round(perf_counter() - started),
    }
    print(f"settings: {json.dumps(run_settings)}")
    twin_sensors = settings.short_window.twin_sensors
    print(
        f"filter latency, {twin_sensors} sensors x 200 readings: {json.dumps(latency)}"
    )
    for row in rows_of:
        if row != "none":
            print(f"{row}: keeps={keeps_cleaning(runs, row)}")
    print(f"picked: {pick_filter(runs, latency) or 'none'}")
    for title, table in runs.items():
        print(f"\n## {title}\n")
        print(markdown_table(frame_rows(mean_sd_frame(table))))


def clean_score(
    rows_of: dict[str, str | None], injection_seeds: tuple[int, ...]
) -> Runs:
    """clean_seed for every row on every injection seed, printed as each finishes;
    the baseline's ("none") test 1 false alarms set the matched rows of the filters
    after it, and its false-alarm profile is added."""
    settings = get_research_settings()
    short_sources = settings.short_window.short_sources
    runs: Runs = {}
    for injection_seed in injection_seeds:
        alarms: dict[str, float] = {}  # the baseline's test 1 false alarms, this seed
        for row, clean in rows_of.items():
            seed_runs, model, tables = clean_seed(injection_seed, clean, alarms)
            merge_runs(runs, seed_runs)
            if clean == "none":
                for source in short_sources:
                    baseline = seed_runs[f"Test 1, {source}"]["none"][0]
                    alarms[source] = baseline["false_alarms"]
                    title = settings.recheck.matched_title.format(source)
                    add_run(runs, title, "none", baseline)
                for name, metrics in false_alarm_profile(model, tables).items():
                    add_run(runs, "False alarms of the baseline", name, metrics)
            print(f"{row}, injection seed {injection_seed} done", flush=True)
    return runs


# section 11: the short-window model's Kalman tuning


def kalman_preprocess(setup: KalmanSettings) -> PreprocessSettings:
    """The default preprocess settings with this Kalman cleaning switched on."""
    return get_settings().preprocess.model_copy(
        update={"clean_method": "kalman", "kalman": setup}
    )


def setup_name(setup: KalmanSettings) -> str:
    """A readable name: mode, noise and its strength, jumps."""
    strength = (
        f"ratio {setup.process_ratio:g}"
        if setup.noise == "fixed"
        else f"scale {setup.process_scale:g}"
    )
    jumps = "no jumps" if setup.jump_sigmas is None else f"jumps {setup.jump_sigmas:g}"
    return f"{setup.mode}, {setup.noise} {strength}, {jumps}"


def simplicity(setup: KalmanSettings) -> tuple[int, int, bool]:
    """Lower is simpler: filter before smoother, fixed before estimated noise, no
    pass-through before pass-through."""
    return (
        KALMAN_MODES.index(setup.mode),
        KALMAN_NOISES.index(setup.noise),
        setup.jump_sigmas is not None,
    )


def unseen_score(scored: ScoredSetups, name: str) -> float:
    return mean_metrics(scored[name][1])["unseen_mean"]


def pick_rank(scored: ScoredSetups, name: str) -> tuple[float, tuple[int, int, bool]]:
    """Lower ranks first: the higher unseen PR-AUC, then (an exact tie) the simpler."""
    return -unseen_score(scored, name), simplicity(scored[name][0])


def pick_setup(scored: ScoredSetups) -> str:
    """The setup with the highest mean unseen-source PR-AUC. No false-alarm gate:
    cleaning ships either way (the user's call), the alarms are reported."""
    return min(scored, key=partial(pick_rank, scored))


def ratio_step(value: float, direction: int) -> float:
    # divide for the lower step: 0.03 / 3 is exactly 0.01, 0.03 * 3**-1 is not
    return value * 3.0 if direction > 0 else value / 3.0


def scale_step(value: float, direction: int) -> float:
    return value * 2.0 if direction > 0 else value / 2.0


def jump_step(value: float, direction: int) -> float:
    return value + direction


def extend_grid(
    base: tuple[float, ...],
    tried: list[float],
    picked: float,
    step: Callable[[float, int], float],
    limit: int | None = None,
) -> float | None:
    """The next value to try when the pick sits on an end of the values tried, at
    most ``limit`` (default edge_steps) past each end of the base grid; None when it
    is inside (or the next value would not be positive)."""
    if limit is None:
        limit = get_research_settings().cleaning.edge_steps
    beyond_low = sum(value < min(base) for value in tried)
    beyond_high = sum(value > max(base) for value in tried)
    if picked == min(tried) and beyond_low < limit:
        candidate = step(picked, -1)
    elif picked == max(tried) and beyond_high < limit:
        candidate = step(picked, 1)
    else:
        return None
    return candidate if candidate > 0 else None


def validation_alarms(
    model: BaselineModel, data: WindowDataset, train: BoolArray
) -> dict[str, float]:
    """Per source, the share of its clean validation windows flagged at the threshold
    the detector would apply live (the source's sampling rate: the generator gets the
    1 s grid's), as alarms_<source>."""
    source_rate = get_research_settings().short_window.source_rate
    validation = late_windows(data, train) & (data.kind == "")
    alarms = {}
    for source in np.unique(data.dataset[validation]):
        rows = validation & (data.dataset == source)
        threshold = model.rate_thresholds.get(source_rate[str(source)], model.threshold)
        flagged = model.score(data.features[rows]) > threshold
        alarms[f"alarms_{source}"] = float(flagged.mean())
    return alarms


def score_tables(
    wide: ShortTables,
    keys: tuple[str, ...] | None = None,
    params: dict[str, Any] | None = None,
) -> Metrics:
    """One seed's tables on validation windows: section 8's score_variant (in-source
    and unseen PR-AUC per source, unseen_mean) and the false alarms of the model
    short_fit trains (one extra fit: score_variant keeps its models). ``keys`` and
    ``params``: the columns (default short_model_keys()) and XGBoost settings."""
    if keys is None:
        keys = short_model_keys()
    metrics = score_variant(wide, keys, params)
    data = select(wide.train, keys)
    train = short_train(data)
    model, _, _ = short_fit(data, train, params, keys=keys)
    return metrics | validation_alarms(model, data, train)


def tune_score(injection_seed: int, setup: KalmanSettings) -> Metrics:
    """One setup on one seed (its tables built once, cached)."""
    return score_tables(
        cached_short_tables(injection_seed, preprocess=kalman_preprocess(setup))
    )


def baseline_score(injection_seed: int) -> Metrics:
    """No cleaning, scored the same way, on section 10's raw tables."""
    return score_tables(cached_short_tables(injection_seed, "none"))


def with_ratio(setup: KalmanSettings, value: float) -> KalmanSettings:
    return setup.model_copy(update={"noise": "fixed", "process_ratio": value})


def with_scale(setup: KalmanSettings, value: float) -> KalmanSettings:
    return setup.model_copy(update={"noise": "estimated", "process_scale": value})


def with_jumps(setup: KalmanSettings, value: float) -> KalmanSettings:
    return setup.model_copy(update={"jump_sigmas": value})


def run_stage(
    title: str,
    setups: list[KalmanSettings],
    seeds: tuple[int, ...],
    scored: ScoredSetups,
    baseline: list[Metrics] | None = None,
) -> list[str]:
    """Score each setup on these seeds (a setup already scored on them is reused),
    print the stage's table (mean ± sd; ``baseline``, the no-cleaning rows of these
    seeds, first when given) and return the setups' names."""
    names = []
    for setup in setups:
        name = setup_name(setup)
        done = scored.get(name, (setup, []))[1]
        missing = seeds[len(done) :]
        scored[name] = (setup, [*done, *(tune_score(s, setup) for s in missing)])
        names.append(name)
        print(f"{title}: {name} done", flush=True)
    baseline_name = get_research_settings().cleaning.baseline_name
    rows = {} if baseline is None else {baseline_name: mean_sd(baseline)}
    rows |= {n: mean_sd(scored[n][1][: len(seeds)]) for n in names}
    print(f"\n## {title}\n")
    print(markdown_table(rows))
    return names


def extend_stage(
    title: str,
    names: list[str],
    tried: list[float],
    base: tuple[float, ...],
    make: Callable[[float], KalmanSettings],
    step: Callable[[float, int], float],
    scored: ScoredSetups,
) -> list[str]:
    """While the best of these setups sits on an end of its grid, try the next value
    past it (extend_grid), up to edge_steps each way."""
    tune_seed = get_research_settings().cleaning.tune_seed
    names, tried = list(names), list(tried)
    while True:
        picked = pick_setup({n: scored[n] for n in names})
        value = extend_grid(base, tried, tried[names.index(picked)], step)
        if value is None:
            return names
        names += run_stage(
            f"{title}, past the edge", [make(value)], (tune_seed,), scored
        )
        tried.append(value)


def confirm(names: list[str], scored: ScoredSetups, baseline: list[Metrics]) -> str:
    """The best three on seed 0, scored on every injection seed; the pick on their
    means."""
    injection_seeds = get_research_settings().common.injection_seeds
    top = sorted(names, key=partial(pick_rank, scored))[:3]
    title = "Confirmed on all seeds"
    run_stage(title, [scored[n][0] for n in top], injection_seeds, scored, baseline)
    return pick_setup(
        {n: (scored[n][0], scored[n][1][: len(injection_seeds)]) for n in top}
    )


def kalman_main() -> None:
    """The staged search: A mode x jumps, B the noise and its strength on A's best,
    C the jump threshold if jumps won; edges extended; the best three confirmed on all
    seeds. Prints every stage (no cleaning beside A and the confirmation), the pick and
    its settings."""
    settings = get_research_settings()
    started = perf_counter()
    baseline = kalman_load(settings.common.injection_seeds)
    picked, scored = kalman_score(baseline)
    print(f"\nseconds: {round(perf_counter() - started)}")
    print(f"picked: {picked}")
    print(f"settings: {json.dumps(scored[picked][0].model_dump())}")


def kalman_load(injection_seeds: tuple[int, ...]) -> list[Metrics]:
    """No cleaning on every injection seed (the cached raw tables)."""
    return [baseline_score(s) for s in injection_seeds]


def kalman_score(baseline: list[Metrics]) -> tuple[str, ScoredSetups]:
    """Stages A, B and C (each stage's table printed), the edges extended, and the
    best three confirmed on all seeds; the pick and every setup scored."""
    cleaning = get_research_settings().cleaning
    scored: ScoredSetups = {}
    seed = (cleaning.tune_seed,)
    stage_a = [
        KalmanSettings(mode=m, jump_sigmas=j) for m in KALMAN_MODES for j in (None, 3.0)
    ]
    names = run_stage(
        "Stage A: filter or smoother, jumps", stage_a, seed, scored, baseline[:1]
    )
    base = scored[pick_setup({n: scored[n] for n in names})][0]
    fixed = run_stage(
        "Stage B: fixed noise",
        [with_ratio(base, r) for r in cleaning.stage_ratios],
        seed,
        scored,
    )
    fixed = extend_stage(
        "Stage B: fixed noise",
        fixed,
        list(cleaning.stage_ratios),
        cleaning.stage_ratios,
        partial(with_ratio, base),
        ratio_step,
        scored,
    )
    estimated = run_stage(
        "Stage B: estimated noise",
        [with_scale(base, s) for s in cleaning.stage_scales],
        seed,
        scored,
    )
    estimated = extend_stage(
        "Stage B: estimated noise",
        estimated,
        list(cleaning.stage_scales),
        cleaning.stage_scales,
        partial(with_scale, base),
        scale_step,
        scored,
    )
    best = scored[pick_setup({n: scored[n] for n in [*names, *fixed, *estimated]})][0]
    if best.jump_sigmas is not None:
        jumps = run_stage(
            "Stage C: jump threshold",
            [with_jumps(best, j) for j in cleaning.stage_jumps],
            seed,
            scored,
        )
        extend_stage(
            "Stage C: jump threshold",
            jumps,
            list(cleaning.stage_jumps),
            cleaning.stage_jumps,
            partial(with_jumps, best),
            jump_step,
            scored,
        )
    picked = confirm(list(scored), scored, baseline)
    return picked, scored
