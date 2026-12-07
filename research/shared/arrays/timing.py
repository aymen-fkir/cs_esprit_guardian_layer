"""Time one source's long build per table runner (#169): the numbers that decide the
order of the next latency parts.

Run as ``uv run python -m research.shared.arrays.timing <source> [--wide]``. The
source is read from the real cache; the builds write into a scratch cache root, so
the arrays runner starts with no clean columns (seed 0) and then reuses them (seed 1).
An untimed build runs first, in its own scratch cache: the first build in a process
is ~20 s slower, and that would land on the first timed runner.
"""

import argparse
import tempfile
import time
from pathlib import Path
from unittest import mock

import yaml

from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.schema import SourceReadings
from research.shared.long_window import long_part, long_source
from research.shared.parallel import reset_chunk_pool
from research.shared.settings import get_research_settings, reset_research_settings

# (table runner, injection seed): arrays seed 1 runs after seed 0, on its clean columns
RUNS = (("objects", 0), ("arrays", 0), ("arrays", 1))


def runner_config(runner: str, folder: Path) -> Path:
    """A copy of the research settings that builds with this table runner."""
    root = find_project_root()
    if root is None:
        raise FileNotFoundError("the timing needs the repository checkout")
    text = (root / "config" / "research.yaml").read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    config["long_window"]["table_runner"] = runner
    path = folder / f"research_{runner}.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def warm_up(
    source: str, data: SourceReadings, window_seconds: float, folder: Path, wide: bool
) -> None:
    """One untimed arrays build, in its own scratch cache: it takes the process's
    one-time start-up, so the timed runs start warm."""
    env = {
        "GUARDIAN_RESEARCH_CONFIG": str(runner_config("arrays", folder)),
        "GUARDIAN_DATA_DIR": str(folder / "warm_up"),
    }
    with mock.patch.dict("os.environ", env):
        reset_research_settings()
        long_part(source, data, window_seconds, 0, wide=wide)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="a long source, e.g. intel_lab")
    parser.add_argument("--wide", action="store_true", help="the wide long table")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    window_seconds = get_research_settings().cleaning.long_tune_window
    start = time.perf_counter()
    data = long_source(args.source)
    print(f"{args.source}: read in {time.perf_counter() - start:.1f} s", flush=True)
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        warm_up(args.source, data, window_seconds, folder, args.wide)
        for runner, seed in RUNS:
            env = {
                "GUARDIAN_RESEARCH_CONFIG": str(runner_config(runner, folder)),
                "GUARDIAN_DATA_DIR": str(folder / "cache"),
            }
            with mock.patch.dict("os.environ", env):
                reset_research_settings()
                reset_chunk_pool()  # every runner starts its workers afresh
                start = time.perf_counter()
                part = long_part(
                    args.source, data, window_seconds, seed, wide=args.wide
                )
                seconds = time.perf_counter() - start
            rows = 0 if part is None else len(part.features)
            per_row = 1000 * seconds / rows if rows else 0.0
            print(
                f"{args.source} {runner} seed {seed}: {seconds:.1f} s, "
                f"{rows} rows, {per_row:.2f} ms a row",
                flush=True,
            )
    reset_research_settings()
    reset_chunk_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
