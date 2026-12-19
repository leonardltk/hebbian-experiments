"""Independent audit of the trace, RUA job outcomes and exact decision JPEGs."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from optics import SIDES, page
from policies import decide


def intervals(rows):
    active = False
    runs = []
    for row in rows:
        if row["cross"] or all(row[s]["down"] for s in SIDES):
            raise ValueError("Simultaneous pens or inter-arm contact")
        for s in SIDES:
            if row[s]["down"]:
                p = row[s]["tip"]
                if not (
                    0.135 <= p[0] <= 0.325 and abs(p[1]) <= 0.135 and p[2] <= 0.014501
                ):
                    raise ValueError("Inconsistent nib/paper contact")
                if not runs or runs[-1]["side"] != s or not active:
                    runs.append({"side": s, "start": row["t"], "points": []})
                runs[-1]["points"].append(page(p))
                runs[-1]["end"] = row["t"]
        active = any(row[s]["down"] for s in SIDES)
    return runs


def length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def reflection_p95(a, b):
    a = np.array(a) * [-1.0, 1.0]
    b = np.array(b)
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return round(float(np.percentile(np.r_[d.min(axis=0), d.min(axis=1)], 95)), 2)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def analyze(out):
    def load(name):
        return json.loads((out / name).read_text())

    identity = load("identity.json")
    require(
        identity["robot"] == "so101-bimanual-mujoco"
        and sorted(identity["arms"]) == list(SIDES),
        "Unexpected simulator identity",
    )
    rows = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    require(
        all(x["t"] < y["t"] for x, y in itertools.pairwise(rows)),
        "Simulation time out of order",
    )
    runs = intervals(rows)
    expected = ["left", "right", "right", "left", "left", "left"]
    if [r["side"] for r in runs] != expected:
        raise ValueError(
            f"Expected six contact intervals; got {[r['side'] for r in runs]}"
        )
    stats = {}
    for s in SIDES:
        marks = [r["points"] for r in runs if r["side"] == s]
        stats[s] = {
            "contact_samples": sum(map(len, marks)),
            "intervals": len(marks),
            "sampled_path_mm": round(sum(length(m) for m in marks), 1),
        }
        require(stats[s]["sampled_path_mm"] > 230, f"{s} contact path too short")
    checks = []
    for turn, s in enumerate(("left", "right", "left"), 1):
        decision = load(f"{turn:02}-{s}.json")
        require(
            load(f"{turn:02}-phase.json")["state"] == "completed", "RUA job incomplete"
        )
        frame = decision["frame"]
        require(frame == f"{turn - 1:02}-{s}_page.jpg", "Wrong observation")
        observed = decide(s, (out / frame).read_bytes(), decision["style"])
        require(
            all(decision[k] == v for k, v in observed.items()),
            "Camera decision did not replay",
        )
        checks.append(
            {
                k: decision[k]
                for k in (
                    "agent",
                    "frame",
                    "intent",
                    "blue_pixels",
                    "coral_pixels",
                    "features",
                )
            }
        )
    blank = decide("right", (out / "00-right_page.jpg").read_bytes())
    missing = decide("left", (out / "01-left_page.jpg").read_bytes())
    require(not blank["strokes"] and not missing["strokes"], "Responded to absent cue")
    mirror = reflection_p95(runs[0]["points"], runs[1]["points"])
    spots = reflection_p95(runs[2]["points"], runs[3]["points"])
    require(mirror < 6 and spots < 6, f"Mirrored paths disagree: {mirror}, {spots}")
    return {
        "profile": identity["robot"],
        "trace_end_s": rows[-1]["t"],
        "changed_samples": len(rows),
        "arms": stats,
        "overlapping_contact_samples": sum(
            all(r[s]["down"] for s in SIDES) for r in rows
        ),
        "arm_collision_samples": sum(r["cross"] for r in rows),
        "mirrored_contour_p95_mm": mirror,
        "mirrored_spot_p95_mm": spots,
        "verified_decisions": checks,
        "blank_right_strokes": len(blank["strokes"]),
        "left_without_coral_strokes": len(missing["strokes"]),
        "contact_intervals": [
            {
                "side": r["side"],
                "start": r["start"],
                "end": r["end"],
                "mm": round(length(r["points"]), 1),
            }
            for r in runs
        ],
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    result = analyze(out)
    report = json.dumps(result, indent=2)
    (out / "evidence.json").write_text(report + "\n")
    print(report)
