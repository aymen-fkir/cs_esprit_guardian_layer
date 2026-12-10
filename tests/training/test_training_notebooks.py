import json
import re
import runpy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = ROOT / "infra" / "airflow" / "training"
NOTEBOOKS = (
    ("short", "short_window_training.py", "short_window", "models/short_window"),
    (
        "long",
        "long_window_training.py",
        "long_window_24h",
        "models/long_window/24h",
    ),
)
REQUIRED_METRICS = {
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
    "fpr",
    "roc_auc_ovr_macro",
}
REQUIRED_ARTIFACTS = {
    "model/model.json",
    "model/meta.json",
    "confusion_matrix.png",
    "roc_curve_ovr.png",
    "pr_curve_ovr.png",
}


def load_module(filename: str) -> str:
    return (TRAINING_DIR / filename).read_text(encoding="utf-8")


def normalized_source(source: str) -> str:
    source = re.sub(
        r"^EXPECTED_LABEL_MODEL = .+$",
        "EXPECTED_LABEL_MODEL = '<label_model>'",
        source,
        flags=re.MULTILINE,
    )
    source = re.sub(
        r"^REFERENCE_MODEL_DIR = .+$",
        "REFERENCE_MODEL_DIR = '<model_dir>'",
        source,
        flags=re.MULTILINE,
    )
    return re.sub(r"short|long", "<horizon>", source, flags=re.IGNORECASE)


def module_structure(module: str) -> list[tuple[str, str]]:
    return [("code", normalized_source(module))]


def make_dataset(path: Path, model_dir: Path, model_name: str) -> None:
    metadata = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    feature_keys = metadata["keys"]
    labels = ["normal", *metadata["classes"]]
    rows: list[dict[str, Any]] = []
    start = datetime(2026, 1, 1, tzinfo=UTC)

    for split_index, split in enumerate(("train", "val", "test")):
        for label_index, label in enumerate(labels):
            for repeat in range(2):
                row: dict[str, Any] = {
                    "label": label,
                    "split": split,
                    "window_end": (
                        start
                        + timedelta(days=split_index, seconds=label_index * 2 + repeat)
                    ).isoformat(),
                    "model_name": model_name,
                    "model_version": model_name,
                }
                row.update(
                    {
                        f"feat_{key}": float(label_index * 10 + repeat + index / 1000)
                        for index, key in enumerate(feature_keys)
                    }
                )
                rows.append(row)

    pl.DataFrame(rows).write_parquet(path)


def test_short_and_long_modules_have_identical_structure() -> None:
    short = load_module(NOTEBOOKS[0][1])
    long = load_module(NOTEBOOKS[1][1])

    assert module_structure(short) == module_structure(long)


@pytest.mark.parametrize(
    ("horizon", "filename", "model_name", "model_dir"),
    NOTEBOOKS,
)
def test_training_module_smoke(
    horizon: str,
    filename: str,
    model_name: str,
    model_dir: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not (ROOT / model_dir / "meta.json").is_file():
        pytest.skip(f"baseline model directory not present: {model_dir}")
    dataset_path = tmp_path / f"{horizon}.parquet"
    output_root = tmp_path / "artifacts"
    make_dataset(dataset_path, ROOT / model_dir, model_name)
    monkeypatch.setenv("GUARDIAN_TRAINING_DATASET", str(dataset_path))
    monkeypatch.setenv("GUARDIAN_TRAINING_OUTPUT_ROOT", str(output_root))

    tracking_record = tmp_path / "tracking.json"
    monkeypatch.setenv("GUARDIAN_TRAINING_TRACKING_RECORD", str(tracking_record))
    import guardian_layer.mlops.training_tracking as tracking

    def offline_publish_training_run(**kwargs: Any) -> SimpleNamespace:
        tracking_record.write_text(
            json.dumps(
                {
                    "horizon": kwargs["horizon"],
                    "dataset_uri": kwargs["dataset_uri"],
                    "split_sizes": kwargs["split_sizes"],
                    "metrics": sorted(kwargs["metrics"]),
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(
            run_id="offline-run",
            model_name="offline-model",
            model_version="1",
        )

    monkeypatch.setattr(tracking, "publish_training_run", offline_publish_training_run)
    runpy.run_path(str(TRAINING_DIR / filename), run_name="__main__")

    run_dirs = list((output_root / horizon).iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    summary = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    assert summary["horizon"] == horizon
    assert REQUIRED_METRICS <= summary["metrics"].keys()
    assert all(
        isinstance(value, (int, float)) and 0 <= value <= 1
        for value in summary["metrics"].values()
    )
    assert REQUIRED_ARTIFACTS <= set(summary["artifacts"])
    assert all((run_dir / artifact).is_file() for artifact in REQUIRED_ARTIFACTS)
    tracking_call = json.loads(tracking_record.read_text(encoding="utf-8"))
    assert tracking_call["horizon"] == horizon
    assert tracking_call["dataset_uri"] == str(dataset_path.resolve())
    assert tracking_call["split_sizes"] == {"train": 6, "val": 6, "test": 6}
    assert "model_size_mb" in tracking_call["metrics"]
