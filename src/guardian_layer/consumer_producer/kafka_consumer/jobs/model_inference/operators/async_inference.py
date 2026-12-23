"""PyFlink ``AsyncFunction`` invoking Triton gRPC and persisting to Supabase."""

from __future__ import annotations

import asyncio
import json
import os
from typing import cast

import numpy as np
from pyflink.common import Row
from pyflink.datastream.functions import RuntimeContext

from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    anomaly_record,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.async_compat import (
    AsyncFunctionBase,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.confirmation import (
    build_confirmation_verdict,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.supabase_sink import (
    ModelOutputRecord,
    SupabaseInferenceSink,
    SupabaseSinkError,
    TransformedWindowRecord,
)
from guardian_layer.models.sensor import Anomalies
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.logger import get_logger

from ..client.triton_grpc import AsyncTritonGrpcClient, normalize_grpc_target
from ..constants import (
    DEFAULT_TRITON_GRPC_TARGET,
    ERROR_CODE_TRITON_TIMEOUT,
    OUTCOME_ANOMALY,
    OUTCOME_CONFIRMATION,
    OUTCOME_DLQ,
    SIGNAL_TRITON_TIMEOUT,
)
from ..exceptions import TritonInferenceError
from ..helpers.batch_codec import decode_batch_row
from ..helpers.dlq import triton_dlq_record
from ..helpers.metadata import ServedMeta, anomaly_scores, threshold_for

logger = get_logger(__name__)


class TritonAsyncInference(AsyncFunctionBase):
    """PyFlink ``AsyncFunction`` sending 20 s feature batches to Triton over gRPC
    and persisting ``TransformedWindow`` + ``ModelOutput`` rows to Supabase.

    Each ``async_invoke`` call:
    1. Persists the 20 s transformed feature rows & metadata to ``transformed_windows``.
    2. Dispatches a non-blocking ``grpc.aio`` RPC to
       ``/inference.GRPCInferenceService/ModelInfer``.
    3. Scores probabilities using per-rate thresholds from the ``meta.json`` of the
       version that answered and persists all sensor verdicts to ``model_outputs``.
    4. Emits tagged ``INFERENCE_OUTCOME_TYPE`` rows: anomalies for
       ``telemetry-anomaly`` and Triton/Supabase failure records (with explicit
       ``signal`` and ``reason``) for ``telemetry-dlq``.
    """

    def __init__(
        self,
        *,
        triton_grpc_url: str | None = None,
        model_name: str = "short_window",
        model_version_fallback: str | None = None,
        mlflow_run_id: str | None = None,
        window_seconds: int = 20,
        meta_path: str | None = None,
        threshold_override: float | None = None,
        max_batch_size: int | None = None,
        request_timeout_s: float | None = None,
        retries: int | None = None,
        backoff_s: float | None = None,
        transform_database_url: str | None = None,
        inference_database_url: str | None = None,
        db_retries: int = 3,
        db_backoff_s: float = 0.5,
    ) -> None:
        super().__init__()
        self._triton_grpc_url = triton_grpc_url
        self._model_name = model_name
        self._model_version_fallback = model_version_fallback
        self._mlflow_run_id = mlflow_run_id
        self._window_seconds = window_seconds
        self._meta_path = meta_path
        self._threshold_override = threshold_override
        self._max_batch_size = max_batch_size
        self._request_timeout_s = request_timeout_s
        self._retries = retries
        self._backoff_s = backoff_s
        self._transform_database_url = transform_database_url
        self._inference_database_url = inference_database_url
        self._db_retries = db_retries
        self._db_backoff_s = db_backoff_s
        self._triton: AsyncTritonGrpcClient | None = None
        self._supabase: SupabaseInferenceSink | None = None
        self._resolved_target = normalize_grpc_target(
            triton_grpc_url or DEFAULT_TRITON_GRPC_TARGET
        )

    def open(self, runtime_context: RuntimeContext) -> None:
        settings = get_settings()
        export_cfg = settings.triton_export

        self._meta = ServedMeta(
            self._meta_path,
            model_name=self._model_name,
            threshold_override=self._threshold_override,
        )
        self._resolved_max_batch_size = (
            export_cfg.max_batch_size
            if self._max_batch_size is None
            else self._max_batch_size
        )
        self._resolved_mlflow_run_id = (
            self._mlflow_run_id
            or os.getenv("MODEL_MLFLOW_RUN_ID", "").strip()
            or os.getenv("MLFLOW_RUN_ID", "").strip()
            or "unknown"
        )

        if self._triton is None:
            target = self._triton_grpc_url or DEFAULT_TRITON_GRPC_TARGET
            self._resolved_target = normalize_grpc_target(target)
            self._triton = AsyncTritonGrpcClient(
                target,
                timeout_s=(
                    export_cfg.request_timeout_s
                    if self._request_timeout_s is None
                    else self._request_timeout_s
                ),
                retries=(
                    export_cfg.retries if self._retries is None else self._retries
                ),
                backoff_s=(
                    export_cfg.backoff_s if self._backoff_s is None else self._backoff_s
                ),
            )

        if self._supabase is None:
            self._supabase = SupabaseInferenceSink(
                transform_database_url=self._transform_database_url,
                inference_database_url=self._inference_database_url,
                retries=self._db_retries,
                backoff_s=self._db_backoff_s,
            )
            if not self._supabase.enabled:
                logger.warning(
                    "Supabase sink disabled: no database URL configured",
                    model=self._model_name,
                )

    def close(self) -> None:
        if self._triton is not None:
            self._triton.close()
        if self._supabase is not None:
            self._supabase.close()

    def _route_dlq(
        self,
        *,
        signal: str,
        reason: str,
        error_code: str,
        cluster_id: str,
        sensor_ids: tuple[str, ...],
        sample_counts: tuple[float, ...],
    ) -> list[Row]:
        logger.error(
            "Model-inference stage failed; routing batch to DLQ",
            signal=signal,
            reason=reason,
            error_code=error_code,
            cluster_id=cluster_id,
            model=self._model_name,
            triton_target=self._resolved_target,
            batch_size=len(sensor_ids),
            sensor_ids=list(sensor_ids),
        )
        payload = triton_dlq_record(
            signal=signal,
            reason=reason,
            error_code=error_code,
            cluster_id=cluster_id,
            model_name=self._model_name,
            triton_target=self._resolved_target,
            sensor_ids=sensor_ids,
            sample_counts=sample_counts,
        )
        return [Row(OUTCOME_DLQ, cluster_id, payload)]

    async def async_invoke(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row
    ) -> list[Row]:
        # the meta the batch is decoded and saved with; scores use the meta of the
        # version that answers, which can differ while a deploy lands
        meta = self._meta.current()
        (
            cluster_id,
            window_start,
            window_end,
            sensor_ids,
            sample_counts,
            sensor_metadata,
            matrix,
        ) = decode_batch_row(value, len(meta.keys))
        if not sensor_ids:
            return []

        emitted: list[Row] = []

        # Separate per-reading confirmation IDs from persisted window metadata so
        # transformed_windows.features["metadata"] stays compact.
        confirmation_ids_per_sensor: list[list[str]] = []
        clean_metadata: list[dict[str, object]] = []
        for meta_dict in sensor_metadata:
            meta_copy = dict(meta_dict)
            raw_rids = meta_copy.pop("confirmation_reading_ids", None)
            if isinstance(raw_rids, list):
                confirmation_ids_per_sensor.append([str(r) for r in raw_rids if r])
            else:
                confirmation_ids_per_sensor.append([])
            clean_metadata.append(meta_copy)

        # 1. Persist transformed window features + metadata to Supabase (non-blocking)
        transformed_window_ids: dict[str, int] = {}
        if self._supabase is not None and self._supabase.enabled:
            tw_records = [
                TransformedWindowRecord(
                    sensor_id=sensor_id,
                    window_start=window_start,
                    window_end=window_end,
                    features={
                        **{
                            key: float(matrix[idx, col])
                            for col, key in enumerate(meta.keys)
                        },
                        "sample_count": float(sample_count),
                        "metadata": meta_dict,
                    },
                )
                for idx, (sensor_id, sample_count, meta_dict) in enumerate(
                    zip(sensor_ids, sample_counts, clean_metadata, strict=True)
                )
            ]
            try:
                transformed_window_ids = await asyncio.to_thread(
                    self._supabase.persist_transformed_windows, tw_records
                )
            except SupabaseSinkError as exc:
                emitted.extend(
                    self._route_dlq(
                        signal=exc.signal,
                        reason=exc.reason,
                        error_code=exc.error_code,
                        cluster_id=cluster_id,
                        sensor_ids=sensor_ids,
                        sample_counts=sample_counts,
                    )
                )

        # 2. Run async gRPC inference on Triton
        assert self._triton is not None
        try:
            probabilities, served_version = await self._triton.infer_with_version(
                self._model_name, matrix, self._resolved_max_batch_size
            )
            expected_shape = (len(sensor_ids), len(meta.classes) + 1)
            if probabilities.shape != expected_shape:
                raise TritonInferenceError(
                    f"Triton returned shape {probabilities.shape} for "
                    f"{self._model_name}, expected {expected_shape}"
                )
            if not np.isfinite(probabilities).all():
                raise TritonInferenceError(
                    f"Triton returned non-finite probabilities for {self._model_name}"
                )
            try:
                served_meta = self._meta.for_version(served_version)
            except FileNotFoundError as error:
                # a rollback removes the folder before Triton stops serving it
                raise TritonInferenceError(
                    f"Triton answered with version {served_version} of "
                    f"{self._model_name}, which has no metadata file: {error}"
                ) from error
        except TritonInferenceError as exc:
            emitted.extend(
                self._route_dlq(
                    signal=exc.signal,
                    reason=exc.reason,
                    error_code=exc.error_code,
                    cluster_id=cluster_id,
                    sensor_ids=sensor_ids,
                    sample_counts=sample_counts,
                )
            )
            return emitted

        # 3. Score verdicts and emit anomalies + persist ModelOutput rows
        resolved_version = (
            served_version or self._model_version_fallback or self._model_name
        )
        scores, class_indices = anomaly_scores(probabilities)
        model_output_records: list[ModelOutputRecord] = []
        flagged = 0

        for sensor_id, sample_count, score, class_index, rids in zip(
            sensor_ids,
            sample_counts,
            scores,
            class_indices,
            confirmation_ids_per_sensor,
            strict=True,
        ):
            cutoff = threshold_for(
                served_meta,
                sample_count,
                window_seconds=float(self._window_seconds),
            )
            score_val = float(score)
            is_anomaly = score_val > cutoff
            label: Anomalies | None = None
            if is_anomaly:
                label = served_meta.classes[int(class_index) - 1]
                record = anomaly_record(sensor_id, label)
                emitted.append(
                    Row(OUTCOME_ANOMALY, sensor_id, record.model_dump_json())
                )
                flagged += 1

            trust = max(0.0, min(1.0, 1.0 - score_val))
            reasons = [label.value] if label is not None else []
            for rid in rids:
                verdict = build_confirmation_verdict(
                    reading_id=rid,
                    device_id=sensor_id,
                    trusted=not is_anomaly,
                    trust=trust,
                    reasons=reasons,
                )
                emitted.append(Row(OUTCOME_CONFIRMATION, sensor_id, verdict))

            window_id = transformed_window_ids.get(sensor_id)
            if window_id is not None:
                model_output_records.append(
                    ModelOutputRecord(
                        transformed_window_id=window_id,
                        sensor_id=sensor_id,
                        window_end=window_end,
                        score=score_val,
                        is_anomaly=is_anomaly,
                        model_name=self._model_name,
                        model_version=resolved_version,
                        mlflow_run_id=self._resolved_mlflow_run_id,
                    )
                )

        if (
            self._supabase is not None
            and self._supabase.enabled
            and model_output_records
        ):
            try:
                await asyncio.to_thread(
                    self._supabase.persist_model_outputs, model_output_records
                )
            except SupabaseSinkError as exc:
                emitted.extend(
                    self._route_dlq(
                        signal=exc.signal,
                        reason=exc.reason,
                        error_code=exc.error_code,
                        cluster_id=cluster_id,
                        sensor_ids=sensor_ids,
                        sample_counts=sample_counts,
                    )
                )

        logger.info(
            "Scored 20 s batch on Triton via async gRPC",
            cluster_id=cluster_id,
            model=self._model_name,
            model_version=resolved_version,
            scored=len(sensor_ids),
            flagged=flagged,
            persisted_outputs=len(model_output_records),
        )
        return emitted

    def timeout(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row
    ) -> list[Row]:
        cluster_id = cast(str, value[0]) if len(value) > 0 else "unknown"
        sensor_ids = tuple(json.loads(cast(str, value[3]))) if len(value) > 3 else ()
        sample_counts = (
            tuple(float(c) for c in json.loads(cast(str, value[4])))
            if len(value) > 4
            else ()
        )
        reason = (
            f"Async Triton gRPC inference timed out for cluster {cluster_id} "
            f"(model={self._model_name}, target={self._resolved_target})"
        )
        return self._route_dlq(
            signal=SIGNAL_TRITON_TIMEOUT,
            reason=reason,
            error_code=ERROR_CODE_TRITON_TIMEOUT,
            cluster_id=cluster_id,
            sensor_ids=sensor_ids,
            sample_counts=sample_counts,
        )
