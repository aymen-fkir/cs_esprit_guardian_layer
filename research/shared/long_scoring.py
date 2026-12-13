"""The long-window model's fit, tests and report (#96 part 2), moved out of the
notebook.

Section 9 of the old notebook, second half: ``long_main`` trains and scores the model
on the tables of ``long_window``.
"""

import dataclasses
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import numpy.typing as npt
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from guardian_layer.ai.datasets.windows import LabelledWindows, process_window
from guardian_layer.ai.inference import BaselineModel, LongAnomalyDetector
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import (
    LongPreProcess,
    process_long_window,
)
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import get_dataset_settings
from guardian_layer.utils.schema import (
    BoolArray,
    FloatArray,
    IntArray,
    ReadingColumns,
    WindowDataset,
)
from research.shared.arrays.schema import LongTableSpec
from research.shared.data import source_readings
from research.shared.evaluation import Metrics, base, default_model_dir, ms, share
from research.shared.exceptions import NoSeedsError
from research.shared.long_window import (
    ensure_long_tables,
    long_columns,
    long_keys,
    long_kinds,
    long_table,
    reuse_keys,
    window_name,
)
from research.shared.models import explore_models, save_model
from research.shared.optimization import (
    Runs,
    add_run,
    class_index,
    default_classes,
    late_windows,
)
from research.shared.parallel import reset_chunk_pool
from research.shared.paths import display_model_dir, resolve_model_dir
from research.shared.report import frame_rows, markdown_table, mean_sd_frame
from research.shared.settings import get_research_settings
from research.shared.short_scoring import mean_of, merge_runs
from research.shared.short_window import base_keys, embargo


def long_model_dir() -> Path:
    """Where the long-window models are written; the folder is committed (shipped)."""
    return resolve_model_dir(get_research_settings().long_window.long_model_dir)


def long_column(data: WindowDataset, key: str) -> FloatArray:
    return data.features[:, long_columns().index(key)]


def long_scorable(data: WindowDataset) -> BoolArray:
    """The rows with enough filled grid buckets: LongAnomalyDetector leaves the
    others out."""
    return (
        long_column(data, "lw_grid_points")
        >= get_settings().long_window.min_grid_points
    )


def long_usable(data: WindowDataset) -> BoolArray:
    """The rows a long model may see: scorable, no real fault and no event."""
    return ~data.real_fault & ~data.event & long_scorable(data)


def long_splits(data: WindowDataset) -> tuple[BoolArray, BoolArray, BoolArray]:
    """Fit, validation and test rows. Per source by time: the first train_share
    trains, of which the last VALIDATION_SHARE validates (it picks the thresholds);
    one window of gap before each later part, so no stretch of signal lies on both
    sides."""
    usable = long_usable(data)
    gaps = {str(name): 1 for name in np.unique(data.dataset)}
    test = ~data.train & usable
    train = embargo(data, data.train & usable, test, gaps)
    late = late_windows(data, train)
    early = embargo(data, train & ~late, late, gaps)
    return early, late, test


def per_sensor_day(
    flagged: BoolArray, clean: BoolArray, window_seconds: float
) -> float:
    """Flagged clean windows per sensor-day."""
    days = clean.sum() * window_seconds / 86400
    return float(flagged[clean].sum() / days) if days else float("nan")


def budget_threshold(
    scores: FloatArray, truth: IntArray, window_seconds: float
) -> float:
    """The best-F1 threshold (flag: score > threshold) among those that keep the clean
    rows within the false-alarm budget per sensor-day."""
    budget = get_research_settings().long_window.false_alarms_per_sensor_day
    positive = truth > 0
    clean = np.sort(scores[~positive])[::-1]
    allowed = int(budget * len(clean) * window_seconds / 86400)
    # the lowest threshold within budget: at most ``allowed`` clean scores above it
    floor = float(clean[allowed]) if allowed < len(clean) else -np.inf
    hits = np.sort(scores[positive])
    candidates = np.unique(
        np.concatenate(([floor], np.nextafter(hits[hits > floor], -np.inf)))
    )
    candidates = candidates[candidates >= floor]
    caught = len(hits) - np.searchsorted(hits, candidates, side="right")
    raised = len(clean) - np.searchsorted(clean[::-1], candidates, side="right")
    f1 = 2 * caught / np.maximum(2 * caught + raised + (len(hits) - caught), 1)
    return float(candidates[np.argmax(f1)])


def sample_rate(data: WindowDataset) -> FloatArray:
    """Readings per second each row's source sends (the rate thresholds' key)."""
    injection = get_dataset_settings().injection
    seconds = {
        str(name): injection.sample_seconds[str(name)]
        for name in np.unique(data.dataset)
    }
    return np.array([1.0 / seconds[str(name)] for name in data.dataset])


def rate_thresholds(
    scores: FloatArray,
    truth: IntArray,
    rate: FloatArray,
    pooled: float,
    window_seconds: float,
) -> dict[float, float]:
    """Per-rate thresholds when ``pooled`` leaves a rate over the false-alarm budget,
    else empty. Only rates over budget get their own threshold; every other rate is
    still written out at ``pooled``, because ``BaselineModel.threshold_for`` would
    otherwise give an omitted rate the nearest rate's stricter threshold."""
    budget = get_research_settings().long_window.false_alarms_per_sensor_day
    unique_rates = np.unique(rate)
    over = {
        float(r)
        for r in unique_rates
        if per_sensor_day(scores > pooled, (truth == 0) & (rate == r), window_seconds)
        > budget
    }
    if not over:
        return {}
    return {
        float(r): (
            budget_threshold(scores[rate == r], truth[rate == r], window_seconds)
            if float(r) in over
            else pooled
        )
        for r in unique_rates
    }


def long_fit(
    data: WindowDataset,
    early: BoolArray,
    late: BoolArray,
    keys: tuple[str, ...],
    window_seconds: float,
    columns: tuple[str, ...] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[BaselineModel, Metrics]:
    """Section 4's model on these columns of the ``early`` rows, with the budget
    threshold of the ``late`` rows pooled, tightened per sampling rate only where
    the pooled one goes over budget (``columns``: the table's, ``params``: XGBoost
    settings, both for section 13)."""
    if columns is None:
        columns = long_columns()
    classes = default_classes()
    index = [columns.index(key) for key in keys]
    truth = class_index(data, classes)
    fitted = BaselineModel.fit(
        data.features[early][:, index],
        truth[early],
        get_settings().preprocess.native_method,  # the decoupling of its lw_ columns
        0.5,
        keys,
        classes,
        params=params,
    )
    scores = fitted.score(data.features[late][:, index])
    pooled = budget_threshold(scores, truth[late], window_seconds)
    rates = rate_thresholds(
        scores, truth[late], sample_rate(data)[late], pooled, window_seconds
    )
    model = BaselineModel(
        fitted.classifier,
        fitted.method,
        pooled,
        keys,
        classes,
        rates,
        float(window_seconds),
    )
    # a rate over budget always gets a strictly higher threshold than pooled
    over_count = sum(threshold > pooled for threshold in rates.values())
    return model, {"threshold": pooled, "rates_over_budget": float(over_count)}


def long_scores(
    model: BaselineModel,
    data: WindowDataset,
    rows: BoolArray,
    columns: tuple[str, ...] | None = None,
) -> tuple[FloatArray, BoolArray]:
    """Scores and flags of these rows, each at the threshold of its reading count, as
    the detector applies them (``columns``: the table's)."""
    if columns is None:
        columns = long_columns()
    index = [columns.index(key) for key in model.keys]
    scores = model.score(data.features[rows][:, index])
    counts = long_column(data, "sample_count")[rows]
    thresholds = np.array([model.threshold_for(count) for count in counts])
    return scores, scores > thresholds


def long_report(
    truth: IntArray,
    kind: npt.NDArray[np.str_],
    scores: FloatArray,
    flagged: BoolArray,
    window_seconds: float,
) -> Metrics:
    """Anomaly-or-not metrics, false alarms per sensor-day, recall of each kind."""
    positive = truth > 0
    result = base(positive, flagged) | {
        "pr_auc": float(average_precision_score(positive, scores))
        if positive.any() and (~positive).any()
        else float("nan"),
        "false_alarms_per_sensor_day": per_sensor_day(
            flagged, ~positive, window_seconds
        ),
    }
    for name in long_kinds():
        result[f"recall_{name}"] = share(flagged, kind == name)
    return result


def live_part(name: str) -> tuple[FloatArray, BoolArray] | None:
    """Test 5: live_hours of the source (from its time cut, section 1's read) in live
    20 s windows, as the former detector sent slow sensors to the Intel-only model:
    section 4's columns per sensor-window, and which windows are clean. No faults are
    injected: a window holds 0-1 readings, too few to place one. None when no window
    is left (printed)."""
    dataset_settings = get_dataset_settings()
    injection = dataset_settings.injection
    live_hours = get_research_settings().long_window.live_hours
    data = source_readings(name)
    period = float(data.info.sample_seconds)
    start = float(np.quantile(data.readings.slot, injection.train_share))
    kept = (data.readings.slot >= start) & (
        data.readings.slot < start + live_hours * 3600 / period
    )
    readings = ReadingColumns(
        **{
            f.name: getattr(data.readings, f.name)[kept]
            for f in dataclasses.fields(ReadingColumns)
        }
    )
    sliced = dataclasses.replace(data, readings=readings)
    live = dataset_settings.model_copy(
        update={"injection": injection.model_copy(update={"window_seconds": 20.0})}
    )
    builder = LabelledWindows(live, method="none")
    try:
        groups = builder.window_groups(sliced, 1)  # one reading is a window here
    except ValueError as error:
        print(f"{name} live: skipped: {error}", flush=True)
        return None
    rows, out = builder.window_features(
        sliced, groups, sliced.readings.value, process_window, base_keys()
    )
    return np.array(rows, dtype=np.float64), groups.clean[out]


def live_reports(sources: tuple[str, ...]) -> Runs:
    """Test 5: the Intel-only model on live-shaped windows of each slow source."""
    min_samples = get_settings().preprocess.min_samples
    intel = BaselineModel.load(default_model_dir())
    n_jobs = min(len(sources), get_research_settings().long_window.long_workers)
    try:
        parts = Parallel(n_jobs=n_jobs)(delayed(live_part)(name) for name in sources)
    finally:
        if n_jobs > 1:
            reset_chunk_pool()
    runs: Runs = {}
    count = base_keys().index("sample_count")
    for name, part in zip(sources, parts, strict=True):
        if part is None:
            continue
        features, clean = part
        flagged = intel.score(features) > intel.threshold
        add_run(
            runs,
            "Test 5, Intel-only on live 20 s windows",
            name,
            {
                "windows": float(clean.sum()),
                "readings_per_window": float(features[clean, count].mean()),
                f"share_with_{min_samples}_or_more": share(
                    features[:, count] >= min_samples, clean
                ),
                "false_alarms": share(flagged, clean),
            },
        )
    return runs


def held_out_reports(
    data: WindowDataset,
    test: BoolArray,
    models: dict[str, BaselineModel],
    window_seconds: float,
) -> Runs:
    """Tests 1-3 and the comparisons on the held-out rows of one table."""
    truth = class_index(data, default_classes())
    usable = long_scorable(data)  # the rows LongAnomalyDetector scores
    runs: Runs = {}
    scored = {
        name: long_scores(model, data, np.ones(len(truth), bool))
        for name, model in models.items()
    }
    for name, (scores, flagged) in scored.items():
        add_run(
            runs,
            "Comparisons, all held-out windows",
            name,
            long_report(
                truth[test],
                data.kind[test],
                scores[test],
                flagged[test],
                window_seconds,
            ),
        )
    scores, flagged = scored["long-window"]
    for source in np.unique(data.dataset):
        own = data.dataset == source
        rows = test & own
        if rows.any():  # test 1
            add_run(
                runs,
                "Test 1, held-out windows per source",
                str(source),
                long_report(
                    truth[rows],
                    data.kind[rows],
                    scores[rows],
                    flagged[rows],
                    window_seconds,
                ),
            )
        clean = rows & (truth == 0)
        for title, special in (
            ("Test 2, real faults", data.real_fault & own & usable),
            ("Test 3, events", data.event & own & usable),
        ):
            if special.any():
                for name, (_, flags) in scored.items():
                    if name in ("long-window", "Intel-only (section 4)"):
                        add_run(
                            runs,
                            title,
                            f"{source} / {name}",
                            {
                                "windows": float(special.sum()),
                                "flagged": share(flags, special),
                                "clean_test_flagged": share(flags, clean),
                            },
                        )
    return runs


def family_long_reports(
    data: WindowDataset, early: BoolArray, test: BoolArray, window_seconds: float
) -> Runs:
    """Section 3's model families on the long columns, fitted on the fit rows."""
    truth = class_index(data, default_classes())
    columns = [long_columns().index(key) for key in long_keys()]
    features = data.features[:, columns]
    runs: Runs = {}
    for name, (fit_family, seeds) in explore_models().items():
        for seed in seeds:
            scores, flagged = fit_family(
                features[early], truth[early] > 0, features[test], seed
            )
            add_run(
                runs,
                "Comparisons, all held-out windows",
                f"family: {name}",
                long_report(
                    truth[test], data.kind[test], scores, flagged, window_seconds
                ),
            )
    return runs


def unseen_long_reports(
    data: WindowDataset,
    early: BoolArray,
    late: BoolArray,
    test: BoolArray,
    window_seconds: float,
) -> Runs:
    """Test 4: each source left out of training in turn, scored on its held-out rows
    at the pooled threshold of the others (a new source has no rate of its own)."""
    truth = class_index(data, default_classes())
    runs: Runs = {}
    for source in np.unique(data.dataset):
        own = data.dataset == source
        rows = test & own
        if not rows.any() or not (early & ~own).any():
            continue
        model, _ = long_fit(
            data, early & ~own, late & ~own, long_keys(), window_seconds
        )
        model = BaselineModel(
            model.classifier,
            model.method,
            model.threshold,
            model.keys,
            model.classes,
            None,
            model.window_seconds,
        )
        scores, flagged = long_scores(model, data, rows)
        add_run(
            runs,
            "Test 4, unseen source",
            str(source),
            long_report(truth[rows], data.kind[rows], scores, flagged, window_seconds),
        )
    return runs


def long_latency(model: BaselineModel, window_seconds: float) -> Metrics:
    """process_long_window + LongAnomalyDetector on one Intel Lab window of this
    length, per sensor-day."""
    evaluation = get_research_settings().evaluation
    long_settings = get_settings().long_window
    data = source_readings("intel_lab")
    builder = LabelledWindows(
        get_dataset_settings().long_window(window_seconds), method="none"
    )
    period = float(data.info.sample_seconds)
    window = data.readings.slot // builder.slots_per_window(period)
    rows = np.flatnonzero(window == np.bincount(window).argmax())  # the fullest one
    base_time = datetime.fromtimestamp(float(data.info.start), UTC)
    readings = builder.window_sensors(
        data, rows, data.readings.value, base_time, period
    )
    long_preprocess = LongPreProcess(PreProcess(), Decompose(), long_settings)
    detector = LongAnomalyDetector(model, long_settings.min_grid_points)
    seconds = []
    for run in range(evaluation.warmup + evaluation.repeats):
        started = perf_counter()
        detector.predict_features(
            process_long_window(
                long_preprocess, PreProcess(), Decompose(), "none", readings
            )
        )
        if run >= evaluation.warmup:
            seconds.append(perf_counter() - started)
    sensors = len({reading.sensor_id for reading in readings})
    days = sensors * window_seconds / 86400
    return {
        "sensors": float(sensors),
        "readings": float(len(readings)),
        "p50_ms": ms(seconds, 50),
        "p50_ms_per_sensor_day": ms(seconds, 50) / days,
    }


def long_seed(
    window_seconds: float, injection_seed: int, sources: tuple[str, ...]
) -> tuple[BaselineModel, Runs, Metrics]:
    """One window length, one injection seed: the model and every table."""
    data = long_table(window_seconds, injection_seed, sources)
    early, late, test = long_splits(data)
    main, info = long_fit(data, early, late, long_keys(), window_seconds)
    models = {"long-window": main}
    models["reuse only"] = long_fit(data, early, late, reuse_keys(), window_seconds)[0]
    for name, keys in get_research_settings().long_window.new_features.items():
        kept = tuple(key for key in long_keys() if key not in keys)
        models[f"without {name}"] = long_fit(data, early, late, kept, window_seconds)[0]
    models["Intel-only (section 4)"] = BaselineModel.load(default_model_dir())
    runs = held_out_reports(data, test, models, window_seconds)
    merge_runs(runs, family_long_reports(data, early, test, window_seconds))
    merge_runs(runs, unseen_long_reports(data, early, late, test, window_seconds))
    info |= {
        "rows": float(len(data.kind)),
        "fit_rows": float(early.sum()),
        "validation_rows": float(late.sum()),
        "test_rows": float(test.sum()),
        "sources": float(len(np.unique(data.dataset))),
    }
    return main, runs, info


def long_target(tables: Runs) -> tuple[dict[str, float], bool]:
    """The spec's targets on the pooled comparison table, and whether all are met."""
    pooled = "Comparisons, all held-out windows"
    target = {
        "clean false alarms per sensor-day": mean_of(
            tables, pooled, "long-window", "false_alarms_per_sensor_day"
        ),
        "PR-AUC minus reuse only": mean_of(tables, pooled, "long-window", "pr_auc")
        - mean_of(tables, pooled, "reuse only", "pr_auc"),
        "PR-AUC minus Intel-only": mean_of(tables, pooled, "long-window", "pr_auc")
        - mean_of(tables, pooled, "Intel-only (section 4)", "pr_auc"),
    }
    budget = get_research_settings().long_window.false_alarms_per_sensor_day
    met = (
        target["clean false alarms per sensor-day"] <= budget
        and target["PR-AUC minus reuse only"] > 0
        and target["PR-AUC minus Intel-only"] > 0
    )
    return target, met


def long_run_settings(
    window_seconds: float,
    seeds: tuple[int, ...],
    sources: tuple[str, ...],
    started: float,
) -> dict[str, Any]:
    """What this length's run used, written into its metrics.json."""
    long_settings = get_settings().long_window
    return {
        "window_seconds": window_seconds,
        "grid_seconds": long_settings.grid_seconds,
        "min_grid_points": long_settings.min_grid_points,
        "injection_seeds": seeds,
        "sources": sources,
        "kinds": long_kinds(),
        "budget_per_sensor_day": (
            get_research_settings().long_window.false_alarms_per_sensor_day
        ),
        # a fault is seen once its window closes and the next job runs
        "detection_delay_hours_at_most": (
            f"{window_seconds / 3600:g} + the job interval"
        ),
        "seconds": round(perf_counter() - started),
    }


def long_main(
    sources: tuple[str, ...] | None = None,
    seeds: tuple[int, ...] | None = None,
    windows: tuple[float, ...] | None = None,
) -> None:
    settings = get_research_settings()
    if sources is None:
        sources = settings.long_window.long_sources
    if seeds is None:
        seeds = settings.common.injection_seeds
    if windows is None:
        windows = get_settings().long_window.window_seconds
    live = live_reports(sources)  # test 5: no seed, no window length
    for window_seconds in windows:
        started = perf_counter()  # this length's run, test 5 not included
        tables, saved, seeds_info = long_window_train(
            window_seconds, seeds, sources, live
        )
        model_dir = long_model_dir() / window_name(window_seconds)
        save_model(saved, model_dir)
        latency, target, met = long_window_score(saved, tables, window_seconds)
        run_settings = long_run_settings(window_seconds, seeds, sources, started)
        (model_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "settings": run_settings,
                    "seeds": seeds_info,
                    "target": target | {"met": met},
                    "latency": latency,
                    "tables": tables,
                },
                indent=2,
            )
        )
        relative = display_model_dir(model_dir)
        print(f"\n# {window_name(window_seconds)}: model {relative}")
        print(f"settings: {json.dumps(run_settings)}")
        print(f"latency: {json.dumps(latency)}")
        budget = settings.long_window.false_alarms_per_sensor_day
        print(f"target (<= {budget} per sensor-day, PR-AUC above): met={met}")
        print(json.dumps(target, indent=2))
        for title, table in tables.items():
            print(f"\n## {title}\n")
            print(markdown_table(frame_rows(mean_sd_frame(table))))


def long_window_train(
    window_seconds: float,
    seeds: tuple[int, ...],
    sources: tuple[str, ...],
    live: Runs,
) -> tuple[Runs, BaselineModel, list[Metrics]]:
    """long_seed on every injection seed, printed as each finishes: every table
    (test 5's ``live`` first), the first seed's model (the one written) and each
    seed's info."""
    tables: Runs = {}
    merge_runs(tables, live)
    seeds_info = []
    saved = None
    # every seed's table built first: each source read once (#169)
    ensure_long_tables(
        window_seconds,
        tuple(LongTableSpec(seed, None, False) for seed in seeds),
        sources,
    )
    for injection_seed in seeds:
        model, runs, info = long_seed(window_seconds, injection_seed, sources)
        merge_runs(tables, runs)
        seeds_info.append(info)
        if saved is None:  # the first seed's model is the one written
            saved = model
        name = window_name(window_seconds)
        print(f"{name} seed {injection_seed} done: {json.dumps(info)}", flush=True)
    if saved is None:
        raise NoSeedsError("no injection seed: nothing to write")
    return tables, saved, seeds_info


def long_window_score(
    saved: BaselineModel, tables: Runs, window_seconds: float
) -> tuple[Metrics, dict[str, float], bool]:
    """The saved model's latency, the spec's targets and whether all are met."""
    latency = long_latency(saved, window_seconds)
    target, met = long_target(tables)
    return latency, target, met
