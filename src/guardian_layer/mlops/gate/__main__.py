"""CLI: python -m guardian_layer.mlops.gate <model_name> <version>.

Exits 0 on both pass and reject: a rejection is a result, not a failed task.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from guardian_layer.mlops.gate.gate import run_gate
from guardian_layer.utils.helpers import find_project_root


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare a model version to production"
    )
    parser.add_argument("model_name")
    parser.add_argument("version")
    args = parser.parse_args()
    root = find_project_root(Path.cwd())
    if root is None:
        raise FileNotFoundError("no project root above the current directory")
    status = run_gate(args.model_name, args.version, root)
    print(f"{args.model_name} v{args.version}: {status.value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
