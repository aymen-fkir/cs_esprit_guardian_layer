"""The short-window model's fit, tests, latency and experiments (#96), moved out of
the notebook.

Section 8 of the old notebook, second half: ``short_main`` trains and scores the
model on the tables of ``short_window``; ``generator_main``, ``generalization_main``
and ``tune_main`` are the experiments that chose its data, columns and settings.
"""

import cProfile
import json
import logging
import pstats
import sys
from time import perf_counter
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.ai.inference import AnomalyDetector, BaselineModel
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.schema import (
    Anomalies,
    BoolArray,
    CheckResult,
    FloatArray,
    WindowDataset,
)
from research.shared.evaluation import (
    Metrics,
    base,
    default_model_dir,
    evaluate_seed,
    ms,
    share,
)
from research.shared.exceptions import NoSeedsError
from research.shared.models import explore_models, save_model
from research.shared.optimization import (
    Runs,
    add_run,
    best_threshold,
    class_index,
    default_classes,
    late_windows,
)
from research.shared.paths import research_root
from research.shared.report import (
    frame_rows,
    markdown_table,
    mean_sd,
    mean_sd_frame,
)
from research.shared.settings import get_research_settings
from research.shared.short_window import (
    ShortTables,
    base_keys,
    cached_short_tables,
    decoupling_groups,
    embargo,
    gap_windows,
    latency_window,
    normalizations,
    rate_sources,
    require_kinds,
    select,
    select_tables,
    shape_keys,
    short_kinds,
    short_model_dir,
    short_model_keys,
    short_train,
    short_usable,
    split_counts,
    test_rows,
)


def short_fit(
    data: WindowDataset,
    train: BoolArray,
    params: dict[str, Any] | None = None,
    keys: tuple[str, ...] | None = None,
) -> tuple[BaselineModel, dict[str, float], Metrics]:
    """Section 4's model on the ``train`` rows but the last validation_share of each
    source (``keys``: the data's columns, default base_keys(); ``params``: XGBoost
    settings); the best-F1 threshold on those validation rows for each source and for
    all of them pooled; and what the validation rows give at each.

    The thresholds are picked on the scores of the model returned and that model is
    not refitted: a refit moves the scores, and a 1 s threshold then misses most
    faults (research/short_window/results.md). The model keeps the live source's
    threshold when it trained on that source, else the pooled one, and a threshold
    per sampling rate from rate_sources() (what AnomalyDetector applies). ``params``
    default to short_params.
    """
    settings = get_research_settings()
    classes = default_classes()
    if params is None:
        params = dict(settings.short_window.short_params)
    if keys is None:
        keys = base_keys()
    truth = class_index(data, classes)
    late = late_windows(data, train)
    early = embargo(data, train & ~late, late)
    fitted = BaselineModel.fit(
        data.features[early],
        truth[early],
        "none",
        0.5,
        keys,
        classes,
        params=params,
    )
    scores = np.zeros(len(truth))
    scores[late] = fitted.score(data.features[late])
    groups = {"pooled": late} | {
        str(name): late & (data.dataset == name)
        for name in np.unique(data.dataset[late])
    }
    thresholds, info = {}, {}
    for name, rows in groups.items():
        thresholds[name] = best_threshold(scores[rows], truth[rows])
        validation = base(truth[rows] > 0, scores[rows] > thresholds[name])
        info[f"threshold_{name}"] = thresholds[name]
        info |= {f"validation_{name}_{k}": v for k, v in validation.items()}
    threshold = thresholds.get(settings.live_source, thresholds["pooled"])
    rates = {
        rate: thresholds[source]
        for rate, source in rate_sources().items()
        if source in thresholds
    }
    model = BaselineModel(
        fitted.classifier,
        "none",
        threshold,
        keys,
        classes,
        rates,
        float(settings.common.window_seconds),
    )
    return model, thresholds, info


def binary_report(
    truth: BoolArray, kind: npt.NDArray[np.str_], scores: FloatArray, flagged: BoolArray
) -> Metrics:
    """Anomaly-or-not metrics (false_alarms: share of the normal rows flagged),
    PR-AUC and the recall of each injected kind the model is meant to catch."""
    result = base(truth, flagged) | {
        "pr_auc": float(average_precision_score(truth, scores))
    }
    for name in short_kinds():
        if name != "spoof":
            result[f"recall_{name}"] = share(flagged, kind == name)
    return result


def short_report(
    model: BaselineModel,
    data: WindowDataset,
    rows: BoolArray,
    threshold: float | None = None,
) -> Metrics:
    """binary_report at ``threshold`` (default: the model's), plus precision, recall
    and F1 of each anomaly class it names."""
    classes = default_classes()
    scores, named = model.predict(data.features[rows])
    truth = class_index(data, classes)[rows]
    flagged = scores > (model.threshold if threshold is None else threshold)
    predicted = np.where(flagged, named, 0)
    result = binary_report(truth > 0, data.kind[rows], scores, flagged)
    for index, label in enumerate(classes, start=1):
        is_class, said = truth == index, predicted == index
        result[f"precision_{label}"] = float(
            precision_score(is_class, said, zero_division=0)
        )
        result[f"recall_{label}"] = float(recall_score(is_class, said, zero_division=0))
        result[f"f1_{label}"] = float(f1_score(is_class, said, zero_division=0))
    return result


def spoof_rule_report(data: WindowDataset, rows: BoolArray) -> Metrics:
    """StaticCheck.spoofed_data on these rows: the share of spoof windows it flags,
    of normal windows it flags, and of rows it could not check (no range, too few
    neighbours)."""
    check, keys = StaticCheck(), PreProcess().feature_keys("none")
    results = [
        check.spoofed_data("held-out", dict(zip(keys, row, strict=True)))
        for row in data.features[rows]
    ]
    fired = np.array([result is Anomalies.SPOOFED_DATA for result in results])
    unchecked = np.array([result is CheckResult.NOT_CHECKED for result in results])
    kind = data.kind[rows]
    return {
        "recall_spoof": share(fired, kind == "spoof"),
        "normal_flagged": share(fired, kind == ""),
        "not_checked": float(unchecked.mean()),
    }


def merge_runs(into: Runs, runs: Runs) -> None:
    for title, rows in runs.items():
        for name, metrics in rows.items():
            into.setdefault(title, {}).setdefault(name, []).extend(metrics)


def comparison_models() -> dict[str, BaselineModel]:
    """The current model (section 4, Intel Lab only). The #95 all-sources model was
    not kept, so it is not compared."""
    model_dir = default_model_dir()
    if not (model_dir / get_settings().inference.meta_file).exists():
        sys.exit(f"no model in {model_dir}: run the baseline training section first")
    return {"Intel-only (section 4)": BaselineModel.load(model_dir)}


def family_reports(tables: ShortTables, train: BoolArray) -> Runs:
    """Section 3's model families, anomaly or not, fitted once per seed on the
    training rows and scored on tests 1 and 3 together."""
    classes = default_classes()
    data = tables.train
    truth = class_index(data, classes) > 0
    tests = test_rows(tables)
    scoring = np.concatenate([d.features[rows] for d, rows in tests.values()])
    runs: Runs = {}
    for name, (fit, seeds) in explore_models().items():
        for seed in seeds:
            scores, flagged = fit(data.features[train], truth[train], scoring, seed)
            start = 0
            for title, (d, rows) in tests.items():
                end = start + int(rows.sum())
                add_run(
                    runs,
                    f"Model families: {title}",
                    name,
                    binary_report(
                        class_index(d, classes)[rows] > 0,
                        d.kind[rows],
                        scores[start:end],
                        flagged[start:end],
                    ),
                )
                start = end
    return runs


def unseen_source_reports(
    tables: ShortTables,
    train: BoolArray,
    main: BaselineModel,
    thresholds: dict[str, float],
) -> dict[str, Metrics]:
    """Each source held out of training in turn (same recipe), scored on its test
    rows next to the main model on the same rows. The main model uses the source's
    own threshold; the other only has the pooled threshold of the sources it saw, as
    for a new source live."""
    data = tables.train
    tests = test_rows(tables)
    reports = {}
    for source, title in (
        *(
            (s, f"Test 1, {s}")
            for s in get_research_settings().short_window.short_sources
        ),
        ("generator", "Test 3, generator"),
    ):
        unseen, others, _ = short_fit(
            data, train & (data.dataset != source), keys=main.keys
        )
        d, rows = tests[title]
        reports[f"{source}: seen"] = short_report(main, d, rows, thresholds[source])
        reports[f"{source}: unseen"] = short_report(unseen, d, rows, others["pooled"])
    return reports


def short_latency(model: BaselineModel) -> Metrics:
    """process_window + predict_features on one live-sized window, as section 6,
    with ``model`` as the short-window model (every sensor here is fast); prints
    where one run spends its time."""
    evaluation = get_research_settings().evaluation
    window = latency_window()
    detector, preprocessor, decompose = (
        AnomalyDetector(model),
        PreProcess(),
        Decompose(),
    )
    seconds = []
    for run in range(evaluation.warmup + evaluation.repeats):
        started = perf_counter()
        detector.predict_features(
            process_window(preprocessor, decompose, "none", window)
        )
        if run >= evaluation.warmup:
            seconds.append(perf_counter() - started)
    profiler = cProfile.Profile()
    profiler.enable()
    detector.predict_features(process_window(preprocessor, decompose, "none", window))
    profiler.disable()
    pstats.Stats(profiler).sort_stats("cumulative").print_stats(10)
    return {
        "sensors": float(len({reading.sensor_id for reading in window})),
        "readings": float(len(window)),
        "p50_ms": ms(seconds, 50),
        "p99_ms": ms(seconds, 99),
    }


def short_seed(injection_seed: int) -> tuple[BaselineModel, Runs, dict[str, Any]]:
    """Tests 1 and 3, the unseen sources and the model families for one injection
    seed; the trained model; its thresholds and split counts. The short-window model
    and the families read short_model_keys, the Intel-only model and the spoof rule
    the base columns."""
    settings = get_research_settings().short_window
    model_keys, base_columns = short_model_keys(), base_keys()
    wide = cached_short_tables(injection_seed)
    tables = select_tables(wide, model_keys)
    base_tests = test_rows(select_tables(wide, base_columns))
    data = tables.train
    train = short_train(data)
    require_kinds(data, {"training": train, "test": ~data.train & short_usable(data)})
    short, thresholds, fitted = short_fit(data, train, keys=model_keys)
    others = comparison_models()
    runs: Runs = {}
    for title, (d, rows) in test_rows(tables).items():
        source = title.split(", ")[1]  # "Test 1, grid_frequency" -> grid_frequency
        for name, threshold in (
            ("short-window", thresholds[source]),  # the source's own threshold
            ("short-window, pooled threshold", thresholds["pooled"]),
            (
                "short-window, rate threshold",
                short.rate_thresholds.get(
                    settings.source_rate[source], short.threshold
                ),
            ),
            ("short-window @ 0.5", 0.5),
        ):
            add_run(runs, title, name, short_report(short, d, rows, threshold))
        base_data, base_rows = base_tests[title]  # the same rows, base columns
        for name, model in others.items():
            add_run(runs, title, name, short_report(model, base_data, base_rows))
    whole = tables.whole_second  # same windows and faults, whole-second timestamps
    add_run(
        runs,
        f"Test 1, {settings.short_sources[1]}",
        "short-window, whole-second timestamps",
        short_report(
            short,
            whole,
            ~whole.train & short_usable(whole),
            thresholds[settings.short_sources[1]],
        ),
    )
    generator = select(wide.generator, base_columns)
    add_run(
        runs,
        "Test 3, spoofed_data rule",
        "StaticCheck.spoofed_data",
        spoof_rule_report(generator, ~generator.real_fault & ~generator.event),
    )
    for name, metrics in unseen_source_reports(
        tables, train, short, thresholds
    ).items():
        add_run(runs, "Unseen source", name, metrics)
    merge_runs(runs, family_reports(tables, train))
    return short, runs, {"seed": injection_seed, **fitted, **split_counts(data, train)}


def mean_of(runs: Runs, title: str, row: str, metric: str) -> float:
    return float(np.mean([run[metric] for run in runs[title][row]]))


def short_window_train(
    tables: Runs,
) -> tuple[BaselineModel, list[dict[str, Any]]]:
    """short_seed on every injection seed, its runs merged into ``tables``; the
    first seed's model (the one written) and each seed's info."""
    seeds = []
    saved = None
    for injection_seed in get_research_settings().common.injection_seeds:
        model, runs, info = short_seed(injection_seed)
        merge_runs(tables, runs)
        seeds.append(info)
        if saved is None:  # the first seed's model is the one written
            saved = model
        print(f"injection seed {injection_seed} done: {json.dumps(info)}", flush=True)
    if saved is None:
        raise NoSeedsError("no injection seed: nothing to write")
    return saved, seeds


def add_test_two(tables: Runs, saved: BaselineModel) -> None:
    """Test 2: section 5 on the generator's own labels, with the saved models."""
    for name, model in {"short-window": saved, **comparison_models()}.items():
        for seed in get_research_settings().evaluation.seeds:
            for title, rows in evaluate_seed(model, seed).items():
                for row, metrics in rows.items():
                    add_run(tables, f"Test 2, {title}", f"{name} / {row}", metrics)


def short_target(tables: Runs) -> dict[str, float]:
    """The #96 target's numbers: the clean false alarms of tests 2 and 3 and the
    PR-AUC gain over the Intel-only model on each grid source."""
    clean = "Test 2, Share flagged among windows without a value fault"
    return {
        "test 2 clean false alarms": mean_of(
            tables, clean, "short-window / clean", "model"
        ),
        "test 3 false alarms": mean_of(
            # at the 1 reading/s threshold the detector applies, not the generator's own
            tables,
            "Test 3, generator",
            "short-window, rate threshold",
            "false_alarms",
        ),
        **{
            f"{s} PR-AUC, short minus Intel-only": mean_of(
                tables, f"Test 1, {s}", "short-window", "pr_auc"
            )
            - mean_of(tables, f"Test 1, {s}", "Intel-only (section 4)", "pr_auc")
            for s in get_research_settings().short_window.short_sources
        },
    }


def short_run_settings(started: float) -> dict[str, Any]:
    """What metrics.json records of the run's settings."""
    settings = get_research_settings()
    generator_train_seeds = settings.short_window.generator_train_seeds
    return {
        "window_seconds": settings.common.window_seconds,
        "injection_seeds": settings.common.injection_seeds,
        "generator_training_runs": [
            generator_train_seeds[0],
            generator_train_seeds[-1],
        ],
        "generator_evaluation_runs": settings.evaluation.seeds,
        "generator_run_seconds": settings.generator_duration,
        "gap_windows": gap_windows(),
        "kinds": short_kinds(),
        "seconds": round(perf_counter() - started),
    }


def short_main() -> None:
    # held-out rows are not real alarms: keep them out of the logs
    logging.getLogger("guardian_layer.pipelines.static_check").setLevel(logging.ERROR)
    research = get_research_settings().short_window
    budget = research.false_alarm_budget
    model_root = short_model_dir()
    started = perf_counter()
    tables: Runs = {}
    saved, seeds = short_window_train(tables)
    save_model(saved, model_root)
    latency, target, met = short_window_score(tables, saved, budget)
    settings = short_run_settings(started)
    (model_root / "metrics.json").write_text(
        json.dumps(
            {
                "settings": settings,
                "seeds": seeds,
                "target": target | {"met": met},
                "latency": latency,
                "tables": tables,
            },
            indent=2,
        )
    )
    model_dir = model_root.relative_to(research_root()).as_posix()  # no local path
    print(f"model: {model_dir}; settings: {json.dumps(settings)}")
    print(
        f"latency, {research.twin_sensors} sensors x 200 readings: "
        f"{json.dumps(latency)}"
    )
    print(f"target (false alarms <= {budget}, PR-AUC above): met={met}")
    print(json.dumps(target, indent=2))
    for title, table in tables.items():
        print(f"\n## {title}\n")
        print(markdown_table(frame_rows(mean_sd_frame(table))))


def short_window_score(
    tables: Runs, saved: BaselineModel, budget: float
) -> tuple[Metrics, dict[str, float], bool]:
    """Test 2 added to ``tables``, the saved model's latency, the #96 target and
    whether it is met (false alarms within ``budget``, PR-AUC above Intel-only)."""
    add_test_two(tables, saved)
    latency = short_latency(saved)

    target = short_target(tables)
    met = (
        target["test 2 clean false alarms"] <= budget
        and target["test 3 false alarms"] <= budget
        and all(value > 0 for key, value in target.items() if "PR-AUC" in key)
    )
    return latency, target, met


def score_variant(
    tables: ShortTables,
    keys: tuple[str, ...],
    params: dict[str, Any] | None = None,
    with_generator: bool = True,
    unseen: bool = True,
) -> Metrics:
    """One choice of columns (and XGBoost settings), scored on validation windows
    only: each source's last training windows after the gap. In-source: the model of
    short_fit, which never trained on them. Unseen: a model trained without the
    source, on that source's same windows."""
    data = select(tables.train, keys)
    truth = class_index(data, default_classes()) > 0
    train = short_train(data)
    if not with_generator:
        train &= data.dataset != "generator"
    late = late_windows(data, train)
    sources = [str(source) for source in np.unique(data.dataset[train])]
    model, _, _ = short_fit(data, train, params, keys)
    result = {}
    for source in sources:
        rows = late & (data.dataset == source)
        scores = model.score(data.features[rows])
        result[f"val_pr_auc_{source}"] = float(
            average_precision_score(truth[rows], scores)
        )
    result["val_mean"] = float(np.mean(list(result.values())))
    if unseen and len(sources) > 1:
        for source in sources:
            other, _, _ = short_fit(
                data, train & (data.dataset != source), params, keys
            )
            rows = late & (data.dataset == source)
            scores = other.score(data.features[rows])
            result[f"unseen_pr_auc_{source}"] = float(
                average_precision_score(truth[rows], scores)
            )
        result["unseen_mean"] = float(
            np.mean([result[f"unseen_pr_auc_{source}"] for source in sources])
        )
    return result


def mean_metrics(runs: list[Metrics]) -> dict[str, float]:
    """Each metric's mean over the runs."""
    return {name: float(np.mean([run[name] for run in runs])) for name in runs[0]}


def keeps(candidate: dict[str, float], reference: dict[str, float]) -> bool:
    """The keep rule: the mean unseen-source PR-AUC rises, and no real source's
    in-source validation PR-AUC drops by more than keep_margin (keep_ignored: not
    counted)."""
    settings = get_research_settings().optimization
    if candidate["unseen_mean"] <= reference["unseen_mean"]:
        return False
    return all(
        candidate[name] >= reference[name] - settings.keep_margin
        for name in reference
        if name.startswith("val_pr_auc_") and name not in settings.keep_ignored
    )


def experiment(
    title: str, variants: dict[str, dict[str, Any]], clean: str | None = None
) -> dict[str, list[Metrics]]:
    """Every variant (score_variant arguments) on each injection seed's cached
    tables (``clean``: section 10's filter, as cached_short_tables takes it);
    prints the mean ± sd table and returns the runs per variant."""
    runs: Runs = {}
    for injection_seed in get_research_settings().common.injection_seeds:
        tables = cached_short_tables(injection_seed, clean)
        for name, arguments in variants.items():
            add_run(runs, title, name, score_variant(tables, **arguments))
        print(f"{title}: injection seed {injection_seed} done", flush=True)
    print(f"\n## {title}\n")
    cells = {name: mean_sd(rows) for name, rows in runs[title].items()}
    # markdown_table takes its columns from the first row: fill the short rows
    columns = max(cells.values(), key=len)
    print(
        markdown_table(
            {name: dict.fromkeys(columns, "") | row for name, row in cells.items()}
        )
    )
    return runs[title]


def generator_main() -> None:
    """Does the generator help the grid sources? The grid validation PR-AUC with and
    without it, and what the generator rule makes of the change."""
    variants = generator_build()
    change = generator_score(variants)
    if change <= -0.01:
        verdict = "keep all 50 runs"
    elif change < 0.01:
        verdict = "keep 10 runs"
    else:
        verdict = "drop the generator from training"
    print(f"grid validation PR-AUC without the generator: {change:+.4f} -> {verdict}")


def generator_build() -> dict[str, dict[str, Any]]:
    """The two variants: every source, and every source but the generator."""
    keys = base_keys()
    return {
        "all sources": {"keys": keys, "unseen": False},
        "without the generator": {
            "keys": keys,
            "with_generator": False,
            "unseen": False,
        },
    }


def generator_score(variants: dict[str, dict[str, Any]]) -> float:
    """The experiment's table printed; the change in mean grid validation PR-AUC
    when the generator is left out."""
    runs = experiment("Generator experiment", variants)
    grid = [
        f"val_pr_auc_{source}"
        for source in get_research_settings().short_window.short_sources
    ]
    with_it, without = (
        float(np.mean([mean_metrics(runs[name])[key] for key in grid]))
        for name in variants
    )
    return without - with_it


def best_variant(
    runs: dict[str, list[Metrics]], reference: str, candidates: tuple[str, ...]
) -> str:
    """The candidate that keeps against the reference with the highest mean
    unseen-source PR-AUC; the reference when none keeps."""
    base = mean_metrics(runs[reference])
    best, best_unseen = reference, base["unseen_mean"]
    for name in candidates:
        metrics = mean_metrics(runs[name])
        if keeps(metrics, base) and metrics["unseen_mean"] > best_unseen:
            best, best_unseen = name, metrics["unseen_mean"]
    return best


def generalization_main() -> None:
    """Stage A picks a normalization, stage B adds shape features and each
    decoupling method to it; every pick by the keep rule on validation windows."""
    normal, shape_kept, decoupling, winner = generalization_score()
    print(
        f"stage A: {normal}; stage B: shape kept {shape_kept}, decoupling {decoupling}"
    )
    print(f"winner: {winner}")


def generalization_score() -> tuple[str, bool, str, str]:
    """Stages A, B and (when shape and a method both keep) C, each table printed:
    the normalization, whether shape keeps, the decoupling pick and the winner."""
    choices, groups, shapes = normalizations(), decoupling_groups(), shape_keys()
    stage_a = experiment(
        "Generalization, stage A: normalization",
        {name: {"keys": keys} for name, keys in choices.items()},
    )
    normal = best_variant(stage_a, "base", tuple(choices)[1:])
    keys = choices[normal]
    variants = {
        normal: {"keys": keys},
        f"{normal} + shape": {"keys": (*keys, *shapes)},
        **{
            f"{normal} + {method}": {"keys": (*keys, *group)}
            for method, group in groups.items()
        },
    }
    stage_b = experiment("Generalization, stage B: shape and decoupling", variants)
    shape = f"{normal} + shape"
    shape_kept = keeps(mean_metrics(stage_b[shape]), mean_metrics(stage_b[normal]))
    methods = tuple(f"{normal} + {method}" for method in groups)
    decoupling = best_variant(stage_b, normal, methods)
    winner = best_variant(stage_b, normal, (shape, *methods))
    if shape_kept and decoupling != normal:  # both help alone: try them together
        method = decoupling.removeprefix(f"{normal} + ")
        both = f"{normal} + shape + {method}"
        stage_c = experiment(
            "Generalization, stage C: together",
            {
                normal: {"keys": keys},
                both: {"keys": (*keys, *shapes, *groups[method])},
            },
        )
        if (
            best_variant(stage_c, normal, (both,)) == both
            and mean_metrics(stage_c[both])["unseen_mean"]
            > mean_metrics(stage_b[winner])["unseen_mean"]
        ):
            winner = both
    return normal, shape_kept, decoupling, winner


def tuning_name(params: dict[str, Any]) -> str:
    return (
        f"{params['n_estimators']} trees, depth {params['max_depth']}, "
        f"rate {params['learning_rate']}"
    )


def small_pick(score: dict[str, float]) -> dict[str, Any]:
    """Section 4.3's pick from each setting's score (tuning_name -> score): within
    0.005 of the best, the smallest model (trees x depth: what inference costs)."""
    close = [
        params
        for params in get_research_settings().optimization.tuning_grid
        if score[tuning_name(params)] >= max(score.values()) - 0.005
    ]
    sizes = [params["n_estimators"] * params["max_depth"] for params in close]
    return close[sizes.index(min(sizes))]


def tune_main(keys: tuple[str, ...] | None = None) -> None:
    """Each XGBoost setting on the validation windows (``keys``: the columns,
    default base_keys()); the pick is small_pick of the mean in-source validation
    PR-AUC."""
    if keys is None:
        keys = base_keys()
    variants = tuning_build(keys)
    pick = tuning_score(variants)
    print(f"pick: {tuning_name(pick)} -> SHORT_PARAMS = {pick}")


def tuning_build(keys: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """One variant per XGBoost setting of the tuning grid, on ``keys``."""
    return {
        tuning_name(params): {"keys": keys, "params": params, "unseen": False}
        for params in get_research_settings().optimization.tuning_grid
    }


def tuning_score(variants: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The experiment's table printed; small_pick of the mean validation PR-AUC."""
    runs = experiment("Tuning", variants)
    score = {name: mean_metrics(rows)["val_mean"] for name, rows in runs.items()}
    return small_pick(score)
