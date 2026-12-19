import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.mlops.orchestration.labeler import label_version, labeler_source
from guardian_layer.mlops.training_dataset import download_latest_dataset
from guardian_layer.mlops.training_tracking import publish_training_run
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

ROOT = find_project_root(Path.cwd())
if ROOT is None:
    raise FileNotFoundError("Open the training project inside the repository.")
HORIZON = "long"
EXPECTED_LABEL_MODEL = "long_window_24h"
dataset_override = os.environ.get("GUARDIAN_TRAINING_DATASET")
if dataset_override:
    DATASET_PATH = Path(dataset_override).expanduser().resolve()
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Training dataset does not exist: {DATASET_PATH}")
    DATASET_URI = os.environ.get("GUARDIAN_TRAINING_DATASET_URI", "").strip() or str(
        DATASET_PATH
    )
    DATASET_LAST_MODIFIED = None
else:
    selected_dataset = download_latest_dataset(ROOT, HORIZON)
    DATASET_PATH = selected_dataset.path
    DATASET_URI = selected_dataset.uri
    DATASET_LAST_MODIFIED = selected_dataset.last_modified.isoformat()

dataset = pl.read_parquet(DATASET_PATH)
required_columns = {"label", "split", "window_end", "model_name", "model_version"}
missing_columns = sorted(required_columns - set(dataset.columns))
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")
# the reference is the MLflow version that labeled the windows (#194): the
# features were computed with its keys and window
label_model_version = label_version(
    set(dataset.get_column("model_name").unique().to_list()),
    set(dataset.get_column("model_version").unique().to_list()),
    EXPECTED_LABEL_MODEL,
)
reference_model = labeler_source(get_settings()).meta_for(
    CandidateRef(EXPECTED_LABEL_MODEL, label_model_version)
)
print(f"Label model: {EXPECTED_LABEL_MODEL} v{label_model_version}")
feature_columns = [name for name in dataset.columns if name.startswith("feat_")]
feature_keys = tuple(name.removeprefix("feat_") for name in feature_columns)
if feature_keys != reference_model.keys:
    raise ValueError(
        f"Dataset feature schema does not match the long model. "
        f"Expected {reference_model.keys}, got {feature_keys}."
    )
if not feature_columns:
    raise ValueError("Dataset contains no feat_* columns.")
digest = hashlib.sha256()
with DATASET_PATH.open("rb") as dataset_file:
    for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
        digest.update(chunk)
dataset_hash = digest.hexdigest()
class_names = ("normal", *(str(label) for label in reference_model.classes))
label_to_index = {name: index for index, name in enumerate(class_names)}
unknown_labels = sorted(
    set(dataset.get_column("label").unique().to_list()) - set(label_to_index)
)
if unknown_labels:
    raise ValueError(f"Dataset contains labels unknown to the model: {unknown_labels}")
print(f"Dataset: {DATASET_URI}")
if DATASET_LAST_MODIFIED is not None:
    print(f"Uploaded: {DATASET_LAST_MODIFIED}")
print(f"SHA-256: {dataset_hash}")
print(
    f"Rows: {dataset.height}; features: {len(feature_columns)}; classes: {class_names}"
)

if set(dataset.get_column("split").unique().to_list()) != {"train", "val", "test"}:
    raise ValueError("Dataset split column must contain exactly train, val, and test.")
split_sizes = {
    name: dataset.filter(pl.col("split") == name).height
    for name in ("train", "val", "test")
}
if any(size == 0 for size in split_sizes.values()):
    raise ValueError(f"Every chronological split must be non-empty: {split_sizes}")

ends = [
    datetime.fromisoformat(value.replace("Z", "+00:00"))
    for value in dataset.get_column("window_end").cast(pl.String).to_list()
]
split_ends = {
    name: [
        end
        for end, split in zip(ends, dataset.get_column("split").to_list(), strict=True)
        if split == name
    ]
    for name in ("train", "val", "test")
}
if max(split_ends["train"]) > min(split_ends["val"]) or max(split_ends["val"]) > min(
    split_ends["test"]
):
    raise ValueError(
        "Dataset partitions are not in chronological train/val/test order."
    )


def split_arrays(name):
    rows = dataset.filter(pl.col("split") == name)
    features = rows.select(feature_columns).to_numpy().astype(np.float64, copy=False)
    if not np.isfinite(features).all():
        raise ValueError(f"{name} split contains non-finite feature values.")
    labels = np.asarray(
        [label_to_index[label] for label in rows.get_column("label").to_list()],
        dtype=np.int64,
    )
    return features, labels


X_train, y_train = split_arrays("train")
X_val, y_val = split_arrays("val")
X_test, y_test = split_arrays("test")
all_classes = np.arange(len(class_names))
if set(np.unique(y_train)) != set(all_classes):
    raise ValueError("Training split must contain every model class.")
if set(np.unique(y_val)) != set(all_classes):
    raise ValueError(
        "Validation split must contain every model class to select a threshold."
    )
if set(np.unique(y_test)) != set(all_classes):
    raise ValueError(
        "Test split must contain every model class for required ROC/PR metrics."
    )
print(f"Split sizes: {split_sizes}")

RANDOM_SEED = 0
MODEL_PARAMS = {"n_jobs": 1, "eval_metric": "mlogloss"}
fitted = BaselineModel.fit(
    X_train,
    y_train,
    reference_model.method,
    reference_model.threshold,
    feature_keys,
    reference_model.classes,
    seed=RANDOM_SEED,
    params=MODEL_PARAMS,
)
val_scores, val_anomaly_classes = fitted.predict(X_val)
candidate_thresholds = np.unique(np.concatenate(([0.0], val_scores, [1.0])))
threshold = max(
    candidate_thresholds,
    key=lambda value: f1_score(
        y_val,
        np.where(val_scores > value, val_anomaly_classes, 0),
        labels=all_classes,
        average="macro",
        zero_division=0,
    ),
)
model = BaselineModel(
    fitted.classifier,
    reference_model.method,
    float(threshold),
    feature_keys,
    reference_model.classes,
    rate_thresholds={},
    window_seconds=reference_model.window_seconds,
)
print(f"Validation-selected threshold: {model.threshold:.6f}")
print(f"Hyperparameters: {MODEL_PARAMS}; seed: {RANDOM_SEED}")

test_scores, test_anomaly_classes = model.predict(X_test)
y_pred = np.where(test_scores > model.threshold, test_anomaly_classes, 0)
probabilities = model.classifier.predict_proba(X_test)
macro = precision_recall_fscore_support(
    y_test, y_pred, labels=all_classes, average="macro", zero_division=0
)
weighted = precision_recall_fscore_support(
    y_test, y_pred, labels=all_classes, average="weighted", zero_division=0
)
binary_truth = y_test > 0
binary_pred = y_pred > 0
tn, fp, _, _ = confusion_matrix(binary_truth, binary_pred, labels=[False, True]).ravel()
metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision_macro": float(macro[0]),
    "recall_macro": float(macro[1]),
    "f1_macro": float(macro[2]),
    "precision_weighted": float(weighted[0]),
    "recall_weighted": float(weighted[1]),
    "f1_weighted": float(weighted[2]),
    "fpr": float(fp / (fp + tn)),
    "roc_auc_ovr_macro": float(
        roc_auc_score(
            y_test,
            probabilities,
            labels=all_classes,
            multi_class="ovr",
            average="macro",
        )
    ),
}
if any(not np.isfinite(value) for value in metrics.values()):
    raise ValueError(f"Required test metrics contain non-finite values: {metrics}")
print(json.dumps(metrics, indent=2))

output_root = Path(
    os.environ.get(
        "GUARDIAN_TRAINING_OUTPUT_ROOT",
        Path.home() / ".cache" / "guardian_layer" / "training",
    )
)
run_name = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}_{dataset_hash[:8]}"
run_dir = output_root / HORIZON / run_name
run_dir.mkdir(parents=True, exist_ok=False)
model_dir = run_dir / "model"
model.save(model_dir)
model_size_mb = (model_dir / "model.json").stat().st_size / (1024 * 1024)

matrix = confusion_matrix(y_test, y_pred, labels=all_classes)
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
    ax=ax, xticks_rotation=45, colorbar=False
)
fig.tight_layout()
fig.savefig(run_dir / "confusion_matrix.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
for index, name in enumerate(class_names):
    fpr_values, tpr_values, _ = roc_curve(y_test == index, probabilities[:, index])
    ax.plot(fpr_values, tpr_values, label=name)
ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
ax.set(
    xlabel="False positive rate", ylabel="True positive rate", title="ROC one-vs-rest"
)
ax.legend()
fig.tight_layout()
fig.savefig(run_dir / "roc_curve_ovr.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
for index, name in enumerate(class_names):
    precision_values, recall_values, _ = precision_recall_curve(
        y_test == index, probabilities[:, index]
    )
    ax.plot(recall_values, precision_values, label=name)
ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall one-vs-rest")
ax.legend()
fig.tight_layout()
fig.savefig(run_dir / "pr_curve_ovr.png", dpi=150)
plt.close(fig)

summary = {
    "horizon": HORIZON,
    "dataset_uri": DATASET_URI,
    "dataset_last_modified": DATASET_LAST_MODIFIED,
    "dataset_hash": dataset_hash,
    "split_sizes": split_sizes,
    "feature_keys": list(feature_keys),
    "hyperparameters": MODEL_PARAMS | {"random_state": RANDOM_SEED},
    "threshold": model.threshold,
    "metrics": metrics,
    "model_size_mb": model_size_mb,
    "artifacts": [
        "model/model.json",
        "model/meta.json",
        "confusion_matrix.png",
        "roc_curve_ovr.png",
        "pr_curve_ovr.png",
    ],
}
(run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"Local candidate artifacts: {run_dir.resolve()}")
publication = publish_training_run(
    root=ROOT,
    horizon=HORIZON,
    model=model,
    run_dir=run_dir,
    dataset_uri=DATASET_URI,
    dataset_hash=dataset_hash,
    split_sizes=split_sizes,
    hyperparameters=(
        MODEL_PARAMS | {"random_state": RANDOM_SEED, "threshold": model.threshold}
    ),
    metrics=metrics | {"model_size_mb": model_size_mb},
)
print(f"Local candidate artifacts: {run_dir.resolve()}")
print(
    f"MLflow run {publication.run_id}; registered "
    f"{publication.model_name} version {publication.model_version} "
    "(unchecked: the comparison gate runs next)."
)
