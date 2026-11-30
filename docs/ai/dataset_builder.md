# Dataset builder

Builds a labeled Parquet dataset from Postgres feature windows and uploads it to the Supabase `datasets` bucket. Checkpoint advances only after upload verification.

Package: `guardian_layer.ai.dataset_builder`.

## Package map

```
dataset_builder/
  __init__.py          # public API + build_dataset facade
  factory.py           # DatasetBuilderFactory registry
  errors.py            # typed package errors
  schema.py            # shared dataclasses (WindowRow, PreparedBatch, …)
  interface/           # DatasetBuilder Protocol
  builders/            # one registered builder per file (parquet.py)
  pipeline/            # shared prepare/persist steps as classes
  storage/             # settings, clients, uploaders, verifiers
```

| Package | Owns | Why |
|---|---|---|
| `interface/` | Builder contract | Stable for the factory; implementations can change |
| `builders/` | Format-specific work | A new output type is one module + `@register` |
| `pipeline/` | Shared prepare/persist | Windows, features, label, split, checkpoints stay reusable |
| `storage/` | Settings, clients, upload, verify | Credentials / clients / upload / presence checks stay separate |
| `schema.py` | Dataclasses only | Data shapes are not mixed into step modules |

Same registry idea as `DatasetFactory` + `ai/datasets/` and `TransformerFactory` + `data_transformer/transformer/`.

## Ownership boundaries

**Shared (`DatasetBuildService`)**

1. Resolve labeler + feature keys (`LabelerResolver`, `FeatureRegistry`)
2. Load incremental windows (`WindowSource` + `CheckpointStore`)
3. Validate features and coverage (`CoveragePolicy`)
4. Label and chronological-split (`ChronologicalSplitter`)
5. After a verified upload: save artifact + advance checkpoint

**Parquet builder (`ParquetDatasetBuilder`)**

1. Call `prepare(...)`
2. Serialize with `ParquetSerializer`
3. Build immutable object path `{horizon}/{hash}_{timestamp}.parquet`
4. Upload via injected `Uploader`, verify via injected `ObjectVerifier`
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
  → DatasetBuilderFactory.create("parquet")
  → ParquetDatasetBuilder.build
       → DatasetBuildService.prepare
            WindowSource / FeatureRegistry / Labeler / ChronologicalSplitter
       → ParquetSerializer.serialize
       → Uploader.upload + ObjectVerifier.exists
       → DatasetBuildService.persist
            CheckpointStore.save_artifact + save
```

## API

```python
from datetime import datetime, timezone

from guardian_layer.ai.dataset_builder import build_dataset
from guardian_layer.ai.dataset_builder.storage import (
    SupabaseS3Settings,
    SupabaseS3Uploader,
)
from guardian_layer.storage.database import make_engine

engine = make_engine()  # GUARDIAN_DATABASE_URL
uploader, verifier = SupabaseS3Uploader.from_settings(
    SupabaseS3Settings(bucket="datasets")
)

result = build_dataset(
    "short",  # or "long"
    datetime.now(timezone.utc),
    engine=engine,
    uploader=uploader,
    verifier=verifier,
    # builder_name="parquet",
)
```

Storage pieces in `dataset_builder.storage`:

- `SupabaseS3Settings` / `SupabaseStorageSettings` — Pydantic settings (env aliases)
- `build_s3_client` / `build_supabase_client` — client factories
- `MemoryUploader` / `SupabaseUploader` / `SupabaseS3Uploader` — upload only
- `MemoryObjectVerifier` / `SupabaseObjectVerifier` / `S3ObjectVerifier` — presence checks

## Config

`config/settings.yaml` → `dataset_builder:` (`DatasetBuilderSettings`):

| Key | Default | Meaning |
|---|---|---|
| `builder_name` | `parquet` | Registered builder name |
| `source_table` | `transformed_windows` | Feature table |
| `bucket` | `datasets` | Storage bucket |
| `split_train` / `split_val` / `split_test` | 0.70 / 0.15 / 0.15 | Chronological ratios |
| `min_coverage_short_hours` | 4.0 | Min span for `short` |
| `min_coverage_long_hours` | 72.0 | Min span for `long` |
| `short_model_dir` | `models/short_window` | Short label model |
| `long_model_dir` | `models/long_window/24h` | Long label model |

## Live env

| Variable | Purpose |
|---|---|
| `GUARDIAN_DATABASE_URL` | Prefer `training_writer` |
| `SUPABASE_S3_ENDPOINT` | S3 endpoint (`…/storage/v1/s3`) |
| `SUPABASE_S3_KEY_ID` | Access key |
| `SUPABASE_S3_SECRET_KEY` | Secret key |
| `SUPABASE_S3_REGION` | Region (default `us-east-1`) |

Also accepted: `EndPoint` / `KeyId` / `SecretKey`, or `S3_ENDPOINT` / `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`.

`training_writer` has append-only access on `datasets` (see [SupabaseBucketConfig.md](../SupabaseBucketConfig.md)). Full per-role RLS checks need `DATABASE_URL` + `tests/supabase/`.

## Schema (DB)

Storage models: `src/guardian_layer/storage/models.py`.

- **Source:** `transformed_windows`
- **Feature registry:** `model_feature_sources`
- **Checkpoints:** `dataset_build_checkpoints`
- **Artifacts:** `dataset_build_artifacts`

## Tests

```bash
uv run pytest tests/ai/dataset_builder/ -q
```
