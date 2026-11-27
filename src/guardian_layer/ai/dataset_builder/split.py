"""Chronological train/val/test split (#140)."""

from __future__ import annotations

from dataclasses import dataclass

from guardian_layer.ai.dataset_builder.labeling import LabeledRow


@dataclass(frozen=True, slots=True)
class SplitRow:
    labeled: LabeledRow
    split: str  # train | val | test


def chronological_split(
    rows: list[LabeledRow],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> list[SplitRow]:
    """Oldest → train, middle → val, newest → test. Input must be time-ordered."""
    n = len(rows)
    if n == 0:
        return []
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    # guarantee at least one test row when n >= 3 and ratios leave a remainder
    if train_end == 0 and n > 0:
        train_end = 1
    if val_end <= train_end and n > train_end + 1:
        val_end = train_end + 1
    if val_end >= n and n > 1:
        val_end = n - 1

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


def assert_test_after_train_val(rows: list[SplitRow]) -> None:
    """AC: every test timestamp is strictly later than all train+val timestamps."""
    train_val_ends = [
        r.labeled.window.window_end for r in rows if r.split in ("train", "val")
    ]
    test_ends = [r.labeled.window.window_end for r in rows if r.split == "test"]
    if not train_val_ends or not test_ends:
        return
    max_tv = max(train_val_ends)
    for end in test_ends:
        if end < max_tv:
            raise AssertionError(
                f"test window_end {end} is not later than train/val max {max_tv}"
            )
