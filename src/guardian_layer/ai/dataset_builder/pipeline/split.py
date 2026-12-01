"""Chronological train/val/test split."""

from __future__ import annotations

from datetime import datetime

from guardian_layer.ai.dataset_builder.errors import UnsplittableDataError
from guardian_layer.ai.dataset_builder.schema import LabeledRow, SplitRow


def _is_boundary(ends: list[datetime], i: int) -> bool:
    return i in (0, len(ends)) or ends[i] != ends[i - 1]


def _boundary_after(ends: list[datetime], i: int) -> int:
    """First cut at or after ``i`` that does not split a timestamp."""
    while not _is_boundary(ends, i):
        i += 1
    return i


def _boundary_before(ends: list[datetime], i: int) -> int:
    """Last cut at or before ``i`` that does not split a timestamp."""
    while not _is_boundary(ends, i):
        i -= 1
    return i


class ChronologicalSplitter:
    """Oldest → train, middle → val, newest → test."""

    def split(
        self,
        rows: list[LabeledRow],
        *,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
    ) -> list[SplitRow]:
        n = len(rows)
        if n == 0:
            return []
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        if train_end == 0 and n > 0:
            train_end = 1
        if val_end <= train_end and n > train_end + 1:
            val_end = train_end + 1
        if val_end >= n and n > 1:
            val_end = n - 1
        # rows sharing a window_end (one per sensor) must stay in one split, so
        # test timestamps are strictly later than train/val (#140)
        ends = [row.window.window_end for row in rows]
        train_end = _boundary_after(ends, train_end)
        val_end = _boundary_after(ends, max(val_end, train_end))
        if val_end >= n:
            val_end = _boundary_before(ends, n - 1)
            if val_end == 0:
                raise UnsplittableDataError(rows=n)
            train_end = min(train_end, val_end)

        out: list[SplitRow] = []
        for i, row in enumerate(rows):
            if i < train_end:
                split = "train"
            elif i < val_end:
                split = "val"
            else:
                split = "test"
            out.append(SplitRow(labeled=row, split=split))
        return out
