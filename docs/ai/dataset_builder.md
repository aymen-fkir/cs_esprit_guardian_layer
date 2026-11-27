# Dataset builder

Reusable module that builds a labeled training dataset from Postgres feature windows, writes a hashed Parquet file, and uploads it to Supabase Storage (`datasets` bucket). Checkpoint advances only after the upload is verified.

Package: `guardian_layer.ai.dataset_builder`.

## Flow

1. Load the per-horizon checkpoint (`last_window_end`, `last_id`).
2. Read new rows from `transformed_windows` up to `end_time`.
3. Resolve required feature keys (`model_feature_sources`, else the label model’s keys).
4. Validate every window has those keys; label with the configured model.
5. Require enough wall-clock coverage (`short` ≥ 4h, `long` ≥ 72h).
6. Chronological split 70% train / 15% val / 15% test (oldest → newest).
7. Write deterministic Parquet + SHA-256 (first 8 hex chars in the object name).
8. Upload and verify; then save artifact metadata and advance the checkpoint.

## API

```python
from datetime import datetime, timezone

from guardian_layer.ai.dataset_builder import (
    DatasetBuildResult,
    InsufficientDataError,
    MissingFeaturesError,
    build_dataset,
)
from guardian_layer.ai.dataset_builder.storage_upload import (
    MemoryUploader,      # unit tests
    SupabaseUploader,    # live Storage
)
from guardian_layer.storage.database import make_engine

engine = make_engine()  # GUARDIAN_DATABASE_URL
uploader = SupabaseUploader.from_env("datasets")
# uploader = MemoryUploader()  # offline

result: DatasetBuildResult = build_dataset(
    "short",  # or "long"
    datetime.now(timezone.utc),
    engine=engine,
    uploader=uploader,
)
```

Signature:

```python
build_dataset(
    horizon: Literal["short", "long"],
    end_time: datetime,
    *,
    engine: Engine,
    uploader: Uploader,
    labeler: Labeler | None = None,   # default: disk BaselineModel for that horizon
    register_schema: bool = True,
) -> DatasetBuildResult
```

`DatasetBuildResult` fields: `uri`, `content_hash`, `horizon`, `feature_schema`, `label_model`, `label_model_version`, `row_counts_split`, `row_counts_class`, `time_start`, `time_end`, `artifact_id`, `row_count`.

Errors: `InsufficientDataError` (empty or below min coverage), `MissingFeaturesError` (required key absent on a window).

## Schema

Storage models live in `src/guardian_layer/storage/models.py`.

**Read source — `transformed_windows`**

| Column | Role |
|---|---|
| `id` | Row id (part of the incremental cursor) |
| `sensor_id` | Sensor |
| `window_start` / `window_end` | Window bounds; cursor uses `window_end` |
| `features` | JSONB feature map used for labeling |

**Feature registry — `model_feature_sources`**

| Column | Role |
|---|---|
| `model_name` / `model_version` / `source_table` | Unique key |
| `feature_keys` | Required keys for that model |

**Builder bookkeeping**

`dataset_build_checkpoints` (one row per horizon):

| Column | Role |
|---|---|
| `horizon` | `short` or `long` |
| `last_window_end` / `last_id` | Resume cursor |

`dataset_build_artifacts` (one row per successful build):

| Column | Role |
|---|---|
| `uri` / `content_hash` | Object location and SHA-256 |
| `horizon` / `feature_schema` | Build identity |
| `label_model` / `label_model_version` | Model used for labels |
| `row_counts_split` / `row_counts_class` | Counts |
| `time_start` / `time_end` | Coverage of the batch |

Not used as inputs: `processed_readings` (point series), `model_outputs` (labels are regenerated).

## Config

`config/settings.yaml` → `dataset_builder:` (also `DatasetBuilderSettings`):

| Key | Default | Meaning |
|---|---|---|
| `source_table` | `transformed_windows` | Feature table name |
| `bucket` | `datasets` | Supabase Storage bucket |
| `split_train` / `split_val` / `split_test` | 0.70 / 0.15 / 0.15 | Chronological ratios |
| `min_coverage_short_hours` | 4.0 | Min span for `short` |
| `min_coverage_long_hours` | 72.0 | Min span for `long` |
| `short_model_dir` | `models/short_window` | Disk model for short |
| `long_model_dir` | `models/long_window/24h` | Disk model for long |

## Live env

| Variable | Purpose |
|---|---|
| `GUARDIAN_DATABASE_URL` | Prefer `training_writer` (needs SELECT on windows + write on checkpoint/artifact tables) |
| `SUPABASE_URL` | Project URL |
| `SUPABASE_SERVICE_ROLE_KEY` or `SUPABASE_KEY` | Storage upload |

## Tests

```bash
uv run pytest tests/ai/dataset_builder/ -q
```

Uses in-memory SQLite and `MemoryUploader` (no credentials).
