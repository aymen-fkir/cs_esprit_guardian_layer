# Dataset builder

Builds a labeled Parquet dataset from Postgres feature windows and uploads it to the Supabase `datasets` bucket. Checkpoint advances only after upload verification.

Package: `guardian_layer.ai.dataset_builder`.

## Architecture

Builders are registered by **explicit name** (same style as `DatasetFactory` / `TransformerFactory`):

| Piece | Role |
|---|---|
| `DatasetBuilderFactory` | Decorator registry + `create(name)` |
| `ParquetDatasetBuilder` (`parquet`) | Default registered builder |
| `DatasetBuildService` | Shared pipeline (fetch → label → split → parquet → upload → checkpoint) |
| `schema.py` | Shared dataclasses (`WindowRow`, `LabeledRow`, `SplitRow`, `ParquetArtifact`, `Checkpoint`, `DatasetBuildResult`) |
| `build_dataset(...)` | Compatibility facade; resolves `builder_name` then calls the builder |

Add a new builder type with `@DatasetBuilderFactory.register("<name>")` on a class that implements `build(...)`. Do not edit the factory for each new type.

## Flow

1. Load per-horizon checkpoint (`last_window_end`, `last_id`).
2. Read new `transformed_windows` up to `end_time`.
3. Resolve feature keys (`model_feature_sources`, else labeler keys).
4. Validate features; label with the configured model.
5. Require coverage (`short` ≥ 4h, `long` ≥ 72h).
6. Chronological split 70 / 15 / 15.
7. Write deterministic Parquet + SHA-256 (8-char prefix in object name).
8. Upload + verify; then save artifact metadata and advance checkpoint.

Object keys are immutable (`{horizon}/{hash}_{timestamp}.parquet`). Overwrite is rejected by the S3 uploader.

## API

```python
from datetime import datetime, timezone

from guardian_layer.ai.dataset_builder import build_dataset
from guardian_layer.ai.dataset_builder.storage_upload import SupabaseS3Uploader
from guardian_layer.storage.database import make_engine

engine = make_engine()  # GUARDIAN_DATABASE_URL
uploader = SupabaseS3Uploader.from_env("datasets")

result = build_dataset(
    "short",  # or "long"
    datetime.now(timezone.utc),
    engine=engine,
    uploader=uploader,
    # builder_name="parquet",  # optional; default from settings
)
```

Uploaders:

- `MemoryUploader` — unit tests
- `SupabaseUploader` — Supabase Storage client API
- `SupabaseS3Uploader` — S3-compatible endpoint (preferred for live bucket uploads)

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

`SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY` remain for `SupabaseUploader` (non-S3 client).

Bucket access policy: `training_writer` has append-only `INSERT`/`SELECT` on `datasets` (see [SupabaseBucketConfig.md](../SupabaseBucketConfig.md)). Full per-role RLS checks need `DATABASE_URL` and `tests/supabase/`.

## Schema

Storage models: `src/guardian_layer/storage/models.py`.

- **Source:** `transformed_windows` (`id`, `sensor_id`, `window_start`/`window_end`, `features`)
- **Feature registry:** `model_feature_sources`
- **Checkpoints:** `dataset_build_checkpoints` (one row per horizon)
- **Artifacts:** `dataset_build_artifacts` (uri, hash, schema, counts, time span)

## Tests

Offline (SQLite + `MemoryUploader`):

```bash
uv run pytest tests/ai/dataset_builder/ -q
```

Live S3 smoke (creds in `.env`):

```powershell
# load SUPABASE_S3_* from .env into the process, then:
uv run python -c "from datetime import datetime, timezone; from guardian_layer.ai.dataset_builder.storage_upload import SupabaseS3Uploader; u=SupabaseS3Uploader.from_env('datasets'); k=f'verify/{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_smoke.txt'; print(u.upload(path=k, data=b'ok', content_type='text/plain')); print(u.exists(path=k))"
```

Expect a `s3://datasets/verify/...` URI, `exists=True`, and a `FileExistsError` on re-upload of the same key.
