"""Command line of the Parquet copies (#158), with config/datasets.yaml's settings.

    uv run python -m guardian_layer.ai.datasets.parquet export \\
        --out ../datasets_parquet/full
    uv run python -m guardian_layer.ai.datasets.parquet cut \\
        --full ../datasets_parquet/full --out ../datasets_parquet/shared
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from guardian_layer.ai.dataset_factory import DatasetFactory
from guardian_layer.ai.datasets.parquet.cut import cut_copy
from guardian_layer.ai.datasets.parquet.export import ParquetExporter
from guardian_layer.utils.dataset_config import DatasetSettings, get_dataset_settings


def run_export(args: argparse.Namespace, settings: DatasetSettings) -> None:
    names = args.sources or DatasetFactory.names()
    ParquetExporter(settings).export(names, args.out)


def run_cut(args: argparse.Namespace, settings: DatasetSettings) -> None:
    cut_copy(args.full, args.out, settings)


def parser() -> argparse.ArgumentParser:
    commands = argparse.ArgumentParser(
        prog="python -m guardian_layer.ai.datasets.parquet"
    )
    sub = commands.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="export sources to a full copy")
    export.set_defaults(run=run_export)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument(
        "--sources", nargs="+", help="sources to export (default: every source)"
    )
    cut = sub.add_parser("cut", help="cut the shared copy from a full copy")
    cut.set_defaults(run=run_cut)
    cut.add_argument("--full", type=Path, required=True)
    cut.add_argument("--out", type=Path, required=True)
    return commands


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.run(args, get_dataset_settings())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
