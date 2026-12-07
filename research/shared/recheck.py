"""The re-check of the feature and model choices after cleaning (#128), moved out of
the notebook.

Section 13 of the old notebook: each choice made on raw series (the decoupling
method, the shape features, robust z, the long-only features, the XGBoost settings
and the Kalman setups) is scored again on the cleaned series, each step starting from
the previous steps' picks. Each step saves its pick to picks_path(), so every
``recheck_*_main`` runs alone. Nothing imports this module.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from guardian_layer.utils.config import get_settings
from guardian_layer.utils.schema import WindowDataset
from research.shared.arrays.schema import LongTableSpec
from research.shared.cleaning import (
    kalman_preprocess,
    score_tables,
    setup_name,
    with_jumps,
)
from research.shared.evaluation import Metrics
from research.shared.exceptions import NativeKeysError
from research.shared.long_cleaning import long_settings, long_setups, long_unseen
from research.shared.long_scoring import (
    long_fit,
    long_report,
    long_scores,
    long_splits,
)
from research.shared.long_window import (
    ensure_long_tables,
    long_columns,
    long_extra_methods,
    long_keys,
    long_table,
    wide_long_columns,
)
from research.shared.optimization import class_index, default_classes
from research.shared.paths import cache_root
from research.shared.report import frame_rows, markdown_table, mean_sd, mean_sd_frame
from research.shared.settings import get_research_settings
from research.shared.short_scoring import (
    experiment,
    keeps,
    mean_metrics,
    small_pick,
    tune_main,
    tuning_name,
)
from research.shared.short_window import (
    cached_short_tables,
    decoupling_groups,
    native_keys,
    shape_keys,
    short_model_keys,
)


def picks_path() -> Path:
    """Where each re-check step saves its pick."""
    return cache_root() / "recheck_128_picks.json"


def unseen_sd(runs: list[Metrics]) -> float:
    """The sample sd of unseen_mean over the runs (mean_sd's; 0 for one run)."""
    values = np.array([run["unseen_mean"] for run in runs])
    return float(values.std(ddof=1)) if len(values) > 1 else 0.0


def recheck_keeps(candidate: list[Metrics], incumbent: list[Metrics]) -> bool:
    """Section 8's keep rule, and a mean unseen-source gain larger than the noise:
    max(either's seed sd, recheck_floor)."""
    floor = get_research_settings().recheck.recheck_floor
    new, old = mean_metrics(candidate), mean_metrics(incumbent)
    margin = max(unseen_sd(candidate), unseen_sd(incumbent), floor)
    return keeps(new, old) and new["unseen_mean"] - old["unseen_mean"] > margin


def recheck_pick(
    runs: dict[str, list[Metrics]], incumbent: str, candidates: tuple[str, ...]
) -> str:
    """The candidate that beats the incumbent by recheck_keeps with the highest mean
    unseen-source PR-AUC; the incumbent when none does."""
    best, best_unseen = incumbent, -1.0
    for name in candidates:
        unseen = mean_metrics(runs[name])["unseen_mean"]
        if recheck_keeps(runs[name], runs[incumbent]) and unseen > best_unseen:
            best, best_unseen = name, unseen
    return best


def without_decoupling(keys: tuple[str, ...]) -> tuple[str, ...]:
    """The columns without any decoupling one (n_ keys of every method)."""
    native = native_keys()
    return tuple(key for key in keys if key not in native)


def current_short() -> tuple[str, ...]:
    """The short-window columns shipped when the re-check ran (haar; #128 then
    shipped fft): every step's reference."""
    return (*without_decoupling(short_model_keys()), *decoupling_groups()["haar"])


def load_pick(step: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """The columns an earlier re-check step picked, else ``default`` (printed)."""
    path = picks_path()
    picks = json.loads(path.read_text()) if path.exists() else {}
    if step not in picks:
        print(f"no saved pick for {step!r}: using the shipped columns", flush=True)
        return default
    return tuple(picks[step])


def save_pick(step: str, keys: tuple[str, ...]) -> None:
    """Save a step's picked columns, so the next step's main can run alone."""
    path = picks_path()
    picks = json.loads(path.read_text()) if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(picks | {step: list(keys)}, indent=1))


def decoupling_variants(keys: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """``keys`` without decoupling ("none") and with each method's columns instead."""
    base = without_decoupling(keys)
    return {"none": {"keys": base}} | {
        method: {"keys": (*base, *group)}
        for method, group in decoupling_groups().items()
    }


def recheck_decoupling_main() -> str:
    """Re-check 1: the short model's decoupling method on the cleaned tables, against
    the shipped haar; the same variants on the raw tables are reported, not used
    (they show whether cleaning moved the ranking)."""
    variants = recheck_decoupling_build()
    pick = recheck_decoupling_score(variants)
    save_pick("decoupling", variants[pick]["keys"])
    print(f"pick: {pick}", flush=True)
    return pick


def recheck_decoupling_build() -> dict[str, dict[str, Any]]:
    """The decoupling variants of today's short columns."""
    return decoupling_variants(current_short())


def recheck_decoupling_score(variants: dict[str, dict[str, Any]]) -> str:
    """Both experiments (cleaned, then raw) printed; the pick on the cleaned one."""
    cleaned = experiment("Re-check 1: decoupling, cleaned", variants)
    experiment("Re-check 1: decoupling, raw", variants, clean="none")
    others = tuple(name for name in variants if name != "haar")
    return recheck_pick(cleaned, "haar", others)


def shape_variants(keys: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """``keys`` as they are ("current"), without every shape column ("no shape"),
    and without each shape column in turn ("minus <key>")."""
    shapes = shape_keys()
    return (
        {"current": {"keys": keys}}
        | {"no shape": {"keys": tuple(k for k in keys if k not in shapes)}}
        | {
            f"minus {shape}": {"keys": tuple(k for k in keys if k != shape)}
            for shape in shapes
        }
    )


def recheck_shape_main() -> str:
    """Re-check 2: drop the shape features (all, or one) from re-check 1's pick."""
    variants = recheck_shape_build()
    pick = recheck_shape_score(variants)
    save_pick("shape", variants[pick]["keys"])
    print(f"pick: {pick}", flush=True)
    return pick


def recheck_shape_build() -> dict[str, dict[str, Any]]:
    """The shape variants of re-check 1's pick."""
    return shape_variants(load_pick("decoupling", current_short()))


def recheck_shape_score(variants: dict[str, dict[str, Any]]) -> str:
    """The experiment printed; the pick against "current"."""
    runs = experiment("Re-check 2: shape features", variants)
    others = tuple(name for name in variants if name != "current")
    return recheck_pick(runs, "current", others)


def as_z_score(keys: tuple[str, ...]) -> tuple[str, ...]:
    """The same columns with each robust z value feature (rz_) as its z-score one."""
    return tuple(
        "z_" + key.removeprefix("rz_") if key.startswith("rz_") else key for key in keys
    )


def recheck_normalization_main() -> str:
    """Re-check 3: robust z against z-score, with re-checks 1 and 2's columns."""
    variants = recheck_normalization_build()
    pick = recheck_normalization_score(variants)
    save_pick("normalization", variants[pick]["keys"])
    print(f"pick: {pick}\nfinal short keys: {variants[pick]['keys']}", flush=True)
    return pick


def recheck_normalization_build() -> dict[str, dict[str, Any]]:
    """Re-check 2's columns as they are (robust z) and as z-scores."""
    keys = load_pick("shape", current_short())
    return {"robust z": {"keys": keys}, "z-score": {"keys": as_z_score(keys)}}


def recheck_normalization_score(variants: dict[str, dict[str, Any]]) -> str:
    """The experiment printed; the pick against robust z."""
    runs = experiment("Re-check 3: normalization", variants)
    return recheck_pick(runs, "robust z", ("z-score",))


# re-check 4: the long-window model


def long_haar() -> tuple[str, ...]:
    return tuple(f"lw_{key}" for key in get_settings().preprocess.method_keys["haar"])


def long_native() -> tuple[str, ...]:
    preprocess = get_settings().preprocess
    return tuple(
        f"lw_{key}" for key in preprocess.method_keys[preprocess.native_method]
    )


def incumbent_long() -> tuple[str, ...]:
    """The long-window columns shipped when the re-check ran (haar in the native
    method's place; #128 then shipped fft): re-check 4's reference."""
    keys, native = long_keys(), long_native()
    native_at = keys.index(native[0])
    if keys[native_at : native_at + len(native)] != native:
        raise NativeKeysError(f"{native} is not contiguous in the long keys")
    return (*keys[:native_at], *long_haar(), *keys[native_at + len(native) :])


def long_recheck_score(
    data: WindowDataset,
    keys: tuple[str, ...],
    columns: tuple[str, ...] | None = None,
    params: dict[str, Any] | None = None,
) -> Metrics:
    """long_tune_score's metrics (validation rows) for any columns (the table's,
    default long_columns()) and XGBoost settings: the model fitted on every source,
    and the unseen sources."""
    if columns is None:
        columns = long_columns()
    window = get_research_settings().cleaning.long_tune_window
    early, late, _ = long_splits(data)
    truth = class_index(data, default_classes())
    model, _ = long_fit(data, early, late, keys, window, columns, params)
    scores, flagged = long_scores(model, data, late, columns)
    report = long_report(truth[late], data.kind[late], scores, flagged, window)
    kept = ("pr_auc", "false_alarms_per_sensor_day", "recall_stuck", "recall_drift")
    return {f"val_{key}": report[key] for key in kept} | long_unseen(
        data, early, late, truth, keys, columns, params
    )


def long_keeps(candidate: list[Metrics], incumbent: list[Metrics]) -> bool:
    """The long keep rule: a mean unseen-source gain larger than the noise (as
    recheck_keeps), pooled validation PR-AUC down by keep_margin at most, and the
    validation false alarms within the budget."""
    settings = get_research_settings()
    new, old = mean_metrics(candidate), mean_metrics(incumbent)
    margin = max(
        unseen_sd(candidate), unseen_sd(incumbent), settings.recheck.recheck_floor
    )
    return (
        new["unseen_mean"] - old["unseen_mean"] > margin
        and new["val_pr_auc"] >= old["val_pr_auc"] - settings.optimization.keep_margin
        and new["val_false_alarms_per_sensor_day"]
        <= settings.long_window.false_alarms_per_sensor_day
    )


def long_pick(
    runs: dict[str, list[Metrics]], incumbent: str, candidates: tuple[str, ...]
) -> str:
    """recheck_pick with the long keep rule."""
    best, best_unseen = incumbent, -1.0
    for name in candidates:
        unseen = mean_metrics(runs[name])["unseen_mean"]
        if long_keeps(runs[name], runs[incumbent]) and unseen > best_unseen:
            best, best_unseen = name, unseen
    return best


def align_long_runs(runs: dict[str, list[Metrics]]) -> dict[str, list[Metrics]]:
    """The runs on the metrics every run has, unseen_mean recomputed over the unseen
    sources scorable in every seed and variant: long_unseen skips a source whose
    validation rows lack a class, and that differs between seeds, so the means
    would otherwise rest on different sources."""
    rows = [row for variant in runs.values() for row in variant]
    common = set.intersection(*(set(row) for row in rows)) - {"unseen_mean"}
    unseen = sorted(name for name in common if name.startswith("unseen_"))
    return {
        name: [
            {key: row[key] for key in sorted(common)}
            | {"unseen_mean": float(np.mean([row[key] for key in unseen]))}
            for row in variant
        ]
        for name, variant in runs.items()
    }


def long_experiment(
    title: str, variants: dict[str, tuple[str, ...]], wide: bool = False
) -> dict[str, list[Metrics]]:
    """Every variant (its columns) on each injection seed's 24 h table (``wide``:
    the wide one), one table in memory at a time; prints the mean ± sd table."""
    settings = get_research_settings()
    columns = wide_long_columns() if wide else long_columns()
    runs: dict[str, list[Metrics]] = {name: [] for name in variants}
    seeds = settings.common.injection_seeds
    # every seed's table built first: each source read once (#169)
    ensure_long_tables(
        settings.cleaning.long_tune_window,
        tuple(LongTableSpec(seed, None, wide) for seed in seeds),
    )
    for injection_seed in seeds:
        data = long_table(settings.cleaning.long_tune_window, injection_seed, wide=wide)
        for name, keys in variants.items():
            runs[name].append(long_recheck_score(data, keys, columns))
        print(f"{title}: injection seed {injection_seed} done", flush=True)
    runs = align_long_runs(runs)
    print(f"\n## {title}\n")
    print(markdown_table({name: mean_sd(rows) for name, rows in runs.items()}))
    return runs


def recheck_long_features_main() -> str:
    """Re-check 4a: drop each long-only feature in turn, on the 24 h tables (the wide
    ones once haar is no longer shipped)."""
    variants, wide = recheck_long_features_build()
    pick = recheck_long_features_score(variants, wide)
    save_pick("long_features", variants[pick])
    print(f"pick: {pick}", flush=True)
    return pick


def recheck_long_features_build() -> tuple[dict[str, tuple[str, ...]], bool]:
    """The incumbent long columns and each without one long-only feature; whether
    they need the wide tables."""
    incumbent = incumbent_long()
    variants = {"current": incumbent} | {
        f"minus {key}": tuple(k for k in incumbent if k != key)
        for key in get_research_settings().long_window.long_only
    }
    wide = not set(incumbent) <= set(long_columns())
    return variants, wide


def recheck_long_features_score(
    variants: dict[str, tuple[str, ...]], wide: bool
) -> str:
    """The long experiment printed; the pick against "current"."""
    runs = long_experiment("Re-check 4a: long-only features", variants, wide)
    return long_pick(runs, "current", tuple(variants)[1:])


def long_decoupling_variants(keys: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """``keys`` with haar ("haar"), without decoupling ("none") and with each other
    method's lw_ columns in haar's place."""
    haar = long_haar()
    base = tuple(key for key in keys if key not in haar)
    settings = get_settings().preprocess
    return {"haar": keys, "none": base} | {
        method: (*base, *(f"lw_{key}" for key in settings.method_keys[method]))
        # haar is the reference above; the shipped method is a candidate too
        for method in (*long_extra_methods(), settings.native_method)
        if method != "haar"
    }


def recheck_long_decoupling_main() -> str:
    """Re-check 4b: the long model's decoupling method, on the wide 24 h tables (one
    build a seed, ~50 minutes each, then cached)."""
    variants = recheck_long_decoupling_build()
    pick = recheck_long_decoupling_score(variants)
    save_pick("long_decoupling", variants[pick])
    print(f"pick: {pick}\nfinal long keys: {variants[pick]}", flush=True)
    return pick


def recheck_long_decoupling_build() -> dict[str, tuple[str, ...]]:
    """The long decoupling variants of re-check 4a's pick."""
    return long_decoupling_variants(load_pick("long_features", incumbent_long()))


def recheck_long_decoupling_score(variants: dict[str, tuple[str, ...]]) -> str:
    """The long experiment on the wide tables printed; the pick against haar."""
    runs = long_experiment("Re-check 4b: long decoupling", variants, wide=True)
    return long_pick(runs, "haar", tuple(variants)[1:])


# re-check 5: the XGBoost settings of both models


def long_tuning_score(
    data: WindowDataset,
    keys: tuple[str, ...],
    columns: tuple[str, ...],
    params: dict[str, Any],
) -> Metrics:
    """One XGBoost setting of the long model: pooled validation PR-AUC and false
    alarms only (section 4.3's pick reads in-source scores, so no unseen fits)."""
    window = get_research_settings().cleaning.long_tune_window
    early, late, _ = long_splits(data)
    truth = class_index(data, default_classes())
    model, _ = long_fit(data, early, late, keys, window, columns, params)
    scores, flagged = long_scores(model, data, late, columns)
    report = long_report(truth[late], data.kind[late], scores, flagged, window)
    return {
        "val_pr_auc": report["pr_auc"],
        "val_false_alarms_per_sensor_day": report["false_alarms_per_sensor_day"],
    }


def recheck_tuning_main() -> None:
    """Re-check 5: section 4.3's XGBoost grid on the re-checked columns of both
    models, each picked by small_pick (the long one on pooled validation PR-AUC)."""
    tune_main(load_pick("normalization", current_short()))
    keys, wide = recheck_tuning_load()
    runs = recheck_tuning_score(keys, wide)
    print("\n## Re-check 5: long-window XGBoost settings\n")
    print(markdown_table(frame_rows(mean_sd_frame(runs))))
    score = {name: mean_metrics(rows)["val_pr_auc"] for name, rows in runs.items()}
    print(f"long pick: {tuning_name(small_pick(score))} (today: XGBoost defaults)")


def recheck_tuning_load() -> tuple[tuple[str, ...], bool]:
    """Re-check 4b's long columns and whether they live in the wide tables."""
    keys = load_pick("long_decoupling", incumbent_long())
    # a non-haar pick lives in the wide tables
    wide = not set(keys) <= set(long_columns())
    return keys, wide


def recheck_tuning_score(keys: tuple[str, ...], wide: bool) -> dict[str, list[Metrics]]:
    """Every XGBoost setting of the long model on each injection seed's 24 h table,
    printed as each seed finishes."""
    settings = get_research_settings()
    tuning_grid = settings.optimization.tuning_grid
    columns = wide_long_columns() if wide else long_columns()
    runs: dict[str, list[Metrics]] = {tuning_name(p): [] for p in tuning_grid}
    seeds = settings.common.injection_seeds
    # every seed's table built first: each source read once (#169)
    ensure_long_tables(
        settings.cleaning.long_tune_window,
        tuple(LongTableSpec(seed, None, wide) for seed in seeds),
    )
    for injection_seed in seeds:
        data = long_table(settings.cleaning.long_tune_window, injection_seed, wide=wide)
        for params in tuning_grid:
            score = long_tuning_score(data, keys, columns, params)
            runs[tuning_name(params)].append(score)
        print(f"Re-check 5, long: injection seed {injection_seed} done", flush=True)
    return runs


# re-check 6: the Kalman setups of both models


def best_unseen(runs: dict[str, list[Metrics]]) -> str:
    """The run with the highest mean unseen-source PR-AUC (sections 11 and 12)."""
    scores = {name: mean_metrics(rows)["unseen_mean"] for name, rows in runs.items()}
    return max(scores, key=scores.__getitem__)


def recheck_kalman_main(
    short_params: dict[str, Any] | None = None,
    long_params: dict[str, Any] | None = None,
) -> None:
    """Re-check 6 (``*_params``: re-check 5's XGBoost picks; None: the defaults)."""
    shipped = get_settings().preprocess.kalman
    runs = recheck_kalman_short_score(short_params)
    print("\n## Re-check 6: short-window Kalman\n")
    print(markdown_table(frame_rows(mean_sd_frame(runs))))
    print(f"short pick: {best_unseen(runs)} (today: {setup_name(shipped)})")
    shipped = get_settings().long_window.kalman
    runs = recheck_kalman_long_score(long_params)
    print("\n## Re-check 6: long-window Kalman, seed 0\n")
    print(markdown_table(frame_rows(mean_sd_frame(runs))))
    print(f"long pick: {best_unseen(runs)} (today: {setup_name(shipped)})")


def recheck_kalman_short_score(
    params: dict[str, Any] | None,
) -> dict[str, list[Metrics]]:
    """No cleaning, section 11's pick and its jump neighbours, every seed (cached
    short tables hold every candidate column, so only a missing seed is built)."""
    settings = get_research_settings()
    injection_seeds = settings.common.injection_seeds
    shipped = get_settings().preprocess.kalman
    keys = load_pick("normalization", current_short())
    runs = {
        settings.cleaning.baseline_name: [
            score_tables(cached_short_tables(s, "none"), keys, params)
            for s in injection_seeds
        ]
    }
    for jumps in (3.0, 4.0, 5.0):
        setup = with_jumps(shipped, jumps)
        preprocess = kalman_preprocess(setup)
        runs[setup_name(setup)] = [
            score_tables(cached_short_tables(s, preprocess=preprocess), keys, params)
            for s in injection_seeds
        ]
        print(f"Re-check 6, short: {setup_name(setup)} done", flush=True)
    return runs


def recheck_kalman_long_score(
    params: dict[str, Any] | None,
) -> dict[str, list[Metrics]]:
    """No cleaning and section 12's setups on seed 0, on the re-checked columns."""
    settings = get_research_settings()
    shipped = get_settings().long_window.kalman
    keys = load_pick("long_decoupling", incumbent_long())
    # a non-haar pick lives in the wide tables
    wide = not set(keys) <= set(long_columns())
    columns = wide_long_columns() if wide else long_columns()
    runs: dict[str, list[Metrics]] = {}
    setups = [None, *long_setups(shipped)]
    seed = settings.cleaning.long_tune_seed
    # every setup's table built first: each source read once (#169)
    ensure_long_tables(
        settings.cleaning.long_tune_window,
        tuple(LongTableSpec(seed, long_settings(setup), wide) for setup in setups),
        settings.long_window.long_sources,
    )
    for setup in setups:
        name = settings.cleaning.baseline_name if setup is None else setup_name(setup)
        data = long_table(
            settings.cleaning.long_tune_window,
            settings.cleaning.long_tune_seed,
            settings.long_window.long_sources,
            long_settings(setup),
            wide,
        )
        runs[name] = [long_recheck_score(data, keys, columns, params)]
        print(f"Re-check 6, long: {name} done", flush=True)
    return align_long_runs(runs)
