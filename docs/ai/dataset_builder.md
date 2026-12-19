# Dataset builder

Builds a labeled Parquet dataset from the cleaned readings in Postgres (`processed_readings`) and uploads it to the Supabase `datasets` bucket. Checkpoint advances only after upload verification.

Package: `guardian_layer.ai.dataset_builder`.

## Package map

```
dataset_builder/
  __init__.py          # public API + build_dataset facade
  factory.py           # DatasetBuilderFactory registry
  errors.py            # typed package errors
  schema.py            # shared dataclasses (WindowRow, PreparedBatch, …)
  interface/           # DatasetBuilder ABC
  builders/            # one registered builder per file (parquet.py)
  pipeline/            # shared prepare/persist steps as classes
  storage/             # uploaders, verifiers (client comes from training.datasets)
```

| Package | Owns | Why |
|---|---|---|
| `interface/` | Builder contract | Stable for the factory; implementations can change |
| `builders/` | Format-specific work | A new output type is one module + `@register` |
| `pipeline/` | Shared prepare/persist | Windows, features, label, split, checkpoints stay reusable |
| `storage/` | Upload, verify | The client and its settings are shared with the training task (`training.datasets`) |
| `schema.py` | Dataclasses only | Data shapes are not mixed into step modules |

Same registry idea as `DatasetFactory` + `ai/datasets/` and `TransformerFactory` + `data_transformer/transformer/`.

## Ownership boundaries

**Shared (`DatasetBuildService`)**

1. Take the caller's labeler and resolve the feature keys (`FeatureRegistry`)
2. Read the readings after the checkpoint (`ReadingSource` + `CheckpointStore`) and cut them into windows with their features (`WindowFeatures`)
3. Validate features and coverage (`CoveragePolicy`)
4. Label and chronological-split (`ChronologicalSplitter`)
5. After a verified upload: save artifact + advance checkpoint in one transaction

**Parquet builder (`ParquetDatasetBuilder`)**

1. Call `prepare(...)`
2. Serialize with `ParquetSerializer`
3. Build immutable object path `{horizon}/{hash}_{timestamp}.parquet`
4. Upload via injected `Uploader` (skipped when the object already exists), verify via injected `ObjectVerifier`
5. Call `persist(...)`

Other builders would reuse `prepare` / `persist` and replace only the serialize/upload path.

## How to add a builder

1. Add `builders/<name>.py` with `@DatasetBuilderFactory.register("<name>")`
2. Implement `build(...)` per `interface.DatasetBuilder`
3. Reuse `DatasetBuildService.prepare` / `persist` when the window→label→split path is the same
4. Set `dataset_builder.builder_name` (or pass `builder_name=`) to select it

Do not edit `factory.py` for each new type.

## End-to-end flow (class names)

```
build_dataset
  → DatasetBuilderFactory(default_service()).create("parquet")
  → ParquetDatasetBuilder.build
       → DatasetBuildService.prepare
            ReadingSource / WindowFeatures / FeatureRegistry / Labeler / ChronologicalSplitter
       → ParquetSerializer.serialize
       → ObjectVerifier.exists → Uploader.upload (skipped if present) → ObjectVerifier.exists
       → DatasetBuildService.persist
            CheckpointStore.commit_build (artifact + checkpoint, one transaction)
```

## Windows and features

The builder computes features the way training does (`LabelledWindows` in `ai/datasets/windows.py`), so the labels and features match what the models saw:

- Tumbling, non-overlapping windows of the label model's length (`window_seconds` in its `meta.json`: 20 s short, 24 h long).
- Windows sit on a fixed UTC grid (multiples of the length since the epoch), so every run cuts the same windows.
- One window holds every sensor's readings in its time range, because the spatial features compare a sensor with its peers.
- Features: `process_window` for `short`, `process_long_window` for `long`, with the same `PreProcess` / `Decompose` / `LongPreProcess` settings as the live pipeline.
- Only whole windows are built: a window still open at `end_time` is left for the next run. The first window may be partial if the data starts mid-window.

## API

```python
from datetime import UTC, datetime

from guardian_layer.ai.dataset_builder import build_dataset
from guardian_layer.ai.dataset_builder.storage import S3ObjectVerifier, S3Uploader
from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.orchestration.labeler import labeler_source
from guardian_layer.storage.database import make_engine
from guardian_layer.training.datasets.client import create_s3_client
from guardian_layer.training.datasets.config import load_s3_settings
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

engine = make_engine()  # GUARDIAN_DATABASE_URL
root = find_project_root()
# the same S3 client and settings the training task reads the bucket with
client = create_s3_client(load_s3_settings(root))
bucket = get_settings().dataset_builder.bucket
# windows are labeled by the version of the model holding production in MLflow
configure_mlflow_authentication(root)
# "short_window" for short, "long_window_24h" for long
labeler = labeler_source(get_settings()).labeler_for("short_window")

result = build_dataset(
    "short",  # or "long"
    datetime.now(UTC),
    engine=engine,
    uploader=S3Uploader(client, bucket),
    verifier=S3ObjectVerifier(client, bucket),
    labeler=labeler,
    # builder_name="parquet",
)
```

Storage pieces in `dataset_builder.storage`:

- `Uploader` (ABC) / `S3Uploader` — upload, and `uri(path)` without uploading
- `ObjectVerifier` (ABC) / `S3ObjectVerifier` — presence check with `head_object`; a 404 is "missing", any other error (403, 5xx) is raised
- `S3WriteClient` — the two client calls used; a boto3 client from `create_s3_client` fits

Test doubles (`MemoryUploader`, `MemoryObjectVerifier`, `StubLabeler`) live in `tests/ai/dataset_builder/dataset_builder_fakes.py`.

## Reruns and idempotency

- The object name is `{horizon}/{hash8}_{time_end}.parquet`, so the same windows give the same name.
- If that object already exists (a run that crashed after uploading), the builder reuses it instead of uploading again. This also keeps the S3 keys, which bypass the bucket's append-only RLS rule, from overwriting a file.
- The artifact row and the checkpoint are written in one transaction (`CheckpointStore.commit_build`): both or neither.
- The checkpoint cursor is the end of the last window built. Every sensor's window ending there is built in the same run, so the next build starts exactly where this one stopped.
- A reading stored after its window was built is not included in any dataset. Pass an `end_time` far enough in the past for late readings to have landed (for example the Airflow logical date).
- Two builds of the same horizon at once: the save locks the checkpoint row and checks it has not moved since the batch was read. The second build raises `ConcurrentBuildError` and records nothing; rerun it.
- An upload that is not visible afterwards raises `UploadVerificationError`; nothing is recorded.
- The label model version is the MLflow registry version of the labeling model (#194): the version holding the `production` alias when the build ran.

## Config

`config/settings.yaml` → `dataset_builder:` (`DatasetBuilderSettings`):

| Key | Default | Meaning |
|---|---|---|
| `builder_name` | `parquet` | Registered builder name |
| `bucket` | `datasets` | Storage bucket |
| `split_train` / `split_val` / `split_test` | 0.70 / 0.15 / 0.15 | Chronological ratios |
| `min_coverage_short_hours` | 4.0 | Min span for `short` |
| `min_coverage_long_hours` | 72.0 | Min span for `long` |
| `short_model_dir` | `models/short_window` | Short label model |

## Live env

| Variable | Purpose |
|---|---|
| `GUARDIAN_DATABASE_URL` | Prefer `training_writer` |
| `SUPABASE_S3_ENDPOINT` | S3 endpoint (`…/storage/v1/s3`) |
| `SUPABASE_S3_REGION` | Region |

The S3 keys are read from mounted secret files, not the environment: `secrets/s3_access_key.txt` and `secrets/s3_secret_key.txt` (`load_s3_settings`, shared with the training task).

`training_writer` has append-only access on `datasets` (see [SupabaseBucketConfig.md](../SupabaseBucketConfig.md)). Full per-role RLS checks need `DATABASE_URL` + `tests/supabase/`.

## Schema (DB)

Storage models: `src/guardian_layer/storage/models.py`.

- **Source:** `processed_readings` (`training_writer` gets `SELECT` and an RLS policy on it)
- **Feature registry:** `model_feature_sources`
- **Checkpoints:** `dataset_build_checkpoints`
- **Artifacts:** `dataset_build_artifacts`

## Tests

```bash
uv run pytest tests/ai/dataset_builder/ -q
```
