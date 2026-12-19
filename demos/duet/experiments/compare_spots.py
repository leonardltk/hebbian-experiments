"""Compare two RUA trials with the same opening gesture and different coral spot choices."""

import json
from pathlib import Path

import numpy as np
from evidence import intervals, require

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def compare():
    baseline, altered = [ARTIFACTS / name for name in ("duet03", "duet04")]
    require(
        (baseline / "01-left.json").read_bytes()
        == (altered / "01-left.json").read_bytes(),
        "Opening decision changed",
    )
    result = {}
    for run in (baseline, altered):
        runs = intervals(
            [json.loads(l) for l in (run / "trace.jsonl").read_text().splitlines()]
        )
        require(len(runs) == 6, "Unexpected contact intervals")
        coral = json.loads((run / "02-right.json").read_text())
        blue = json.loads((run / "03-left.json").read_text())

        def extent_center(n, runs=runs):
            p = np.array(runs[n]["points"])
            return ((p.min(axis=0) + p.max(axis=0)) / 2).round(2).tolist()

        result[run.name] = {
            "right_preference": coral["style"],
            "measured_coral_center_mm": extent_center(2),
            "blue_observed_coral_mm": blue["features"]["coral_spot_mm"],
            "measured_blue_center_mm": extent_center(3),
        }
    for side in ("blue", "coral"):
        key = f"measured_{side}_center_mm"
        delta = round(abs(result["duet03"][key][0]) - abs(result["duet04"][key][0]), 2)
        require(delta > 8, f"{side} did not move inwards")
        result[f"{side}_inward_mm"] = delta
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
