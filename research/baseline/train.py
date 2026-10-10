"""Train the #10 baseline anomaly model and write the artifact.

Intel Berkeley Lab data with injected faults (label 1), same split as
research/general_model/explore.py. Writes model.json, meta.json and metrics.json.

Run: uv run python research/baseline/train.py [method] [out_dir]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guardian_layer.ai.inference import BaselineModel  # noqa: E402
from guardian_layer.preprocessing import DEFAULT_METHOD  # noqa: E402
from research.common import build_dataset, report  # noqa: E402

INJECTION_SEED = 0
DEFAULT_OUT = Path("models/anomaly_baseline")


def main(method: str = DEFAULT_METHOD, out: Path = DEFAULT_OUT) -> None:
    data = build_dataset(method, INJECTION_SEED)
    usable = ~data.real_fault
    train, test = data.train & usable, ~data.train & usable
    model = BaselineModel.fit(data.features[train], data.label[train], method)
    scores = model.score(data.features[test])
    metrics = report(
        data.label[test], data.kind[test], scores, scores > model.threshold
    )
    model.save(out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or [DEFAULT_METHOD]), *map(Path, sys.argv[2:3]))  # type: ignore[arg-type]
