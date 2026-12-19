"""Score pixels and physical contacts separately. Never align or rescale a result."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def write(path, result):
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(data)
    path.write_text(data)


def error_summary(e):
    return {
        "rms": round(float(np.mean(e**2) ** 0.5), 4),
        "p95": round(float(np.percentile(e, 95)), 4),
        "max": round(float(np.max(np.abs(e))), 4),
    }


def vision(ref, recovered):
    actual = np.asarray(recovered["down"], bool)
    expected = np.asarray(ref["down"], bool)
    if len(actual) != len(expected):
        raise ValueError("frame count mismatch")
    delta = np.asarray(recovered["xyz"]) - np.asarray(ref["xyz"])
    xy = np.linalg.norm(delta[:, :2], axis=1)
    return {
        "frames": len(actual),
        "expected_strokes": len(ref["strokes"]),
        "observed_strokes": len(recovered["strokes"]),
        "interpolated": recovered["interpolated"],
        "missed_contact": int(np.sum(expected & ~actual)),
        "false_contact": int(np.sum(actual & ~expected)),
        "xy_mm": error_summary(xy),
        "drawing_xy_mm": error_summary(xy[expected]),
        "height_mm": error_summary(abs(delta[:, 2])),
    }


def measured(folder):
    return [
        json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()
    ]


def mm(row):
    x, y, _z = row[1]
    return [-1000 * y, 230 - 1000 * x]


def contact_groups(rows):
    # Group small bounces for lift counting ONLY. Never join them for scoring.
    groups, lifts, gaps = [], [], []
    pending = None
    for down, span in itertools.groupby(rows, key=lambda row: row[2]):
        s = list(span)
        if down:
            if pending is not None:
                if pending["clearance_mm"] >= 3:
                    lifts.append(pending)
                    groups.append([])
                else:
                    gaps.append(pending)
            if not groups:
                groups.append([])
            groups[-1].append(np.array([mm(row) for row in s]))
            end = s[-1]
        elif groups:
            pending = {
                "after_s": end[0],
                "clearance_mm": round(max(row[1][2] * 1000 - 14.5 for row in s), 3),
                "duration_s": round(s[-1][0] - end[0], 4),
            }
    return groups, lifts, gaps


def length(a):
    return float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum())


def sample(a):
    # Sample each continuous run at <= 0.25 mm spacing, including endpoints.
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    u = np.linspace(0, t[-1], int(np.ceil(t[-1] / 0.25)) + 1)
    return np.column_stack([np.interp(u, t, v) for v in a.T])


def nearest(a, b):
    return np.concatenate(
        [
            np.sqrt(((p[:, None, :] - b) ** 2).sum(axis=2).min(axis=1))
            for p in np.array_split(a, max(1, len(a) // 128))
        ]
    )


def physical(ref, rows):
    groups, lifts, gaps = contact_groups(rows)
    runs = [run for group in groups for run in group]
    strokes = [np.asarray(path) for path in ref["strokes"]]
    result = {
        "samples": len(rows),
        "strokes": len(strokes),
        "raw_intervals": len(runs),
        "groups": len(groups),
        "lifts": lifts,
        "small_gaps": len(gaps),
        "largest_small_gap_s": max((item["duration_s"] for item in gaps), default=0),
        "ink_travel_mm": round(sum(map(length, runs)), 2),
        "reference_mm": round(sum(map(length, strokes)), 2),
        "started_up": not rows[0][2],
        "ended_up": not rows[-1][2],
    }
    if len(groups) != len(strokes):
        return result | {"pass": False, "reason": "contact group count"}
    to_sheet, to_ref, endpoints, per_stroke = [], [], [], []
    for target, parts in zip(strokes, groups, strict=True):
        a = sample(target)
        b = np.vstack([sample(p) for p in parts])
        to_sheet.append(nearest(a, b))
        to_ref.append(nearest(b, a))
        endpoints.extend(np.linalg.norm(a[[0, -1]] - b[[0, -1]], axis=1))
        per_stroke.append(
            {
                "raw_intervals": len(parts),
                "reference_points": len(a),
                "measured_points": len(b),
                "combined_mm": error_summary(np.r_[to_sheet[-1], to_ref[-1]]),
            }
        )
    missed = np.concatenate(to_sheet)
    extra = np.concatenate(to_ref)
    both = np.r_[missed, extra]
    result.update(
        target_to_ink_mm=error_summary(missed),
        ink_to_target_mm=error_summary(extra),
        combined_mm=error_summary(both),
        endpoint_mm=error_summary(np.array(endpoints)),
        target_within_nib_pct=round(100 * float((missed <= 1.6).mean()), 2),
        by_stroke=per_stroke,
    )
    result["pass"] = bool(
        result["started_up"]
        and result["ended_up"]
        and np.percentile(both, 95) <= 2
        and both.max() <= 4
        and (missed <= 1.6).mean() >= 0.95
        and max(endpoints) < 4
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("run", type=Path, nargs="?")
    args = parser.parse_args()
    ref = read(args.case, "reference")
    v = vision(ref, read(args.case, "recovered"))
    v["pass"] = bool(
        v["observed_strokes"] == v["expected_strokes"]
        and v["false_contact"] == v["missed_contact"] == 0
        and v["xy_mm"]["rms"] < 0.5
    )
    write(args.case / "vision.json", v)
    ok = v["pass"]
    if args.run:
        p = physical(ref, measured(args.run))
        status = read(args.run, "result") if (args.run / "result.json").exists() else {}
        p["completed_holding"] = (
            status.get("phase") == {"state": "completed"}
            and status.get("mode") == "holding"
        )
        p["pass"] = p["pass"] and p["completed_holding"]
        write(args.run / "score.json", p)
        ok &= p["pass"]
    if not ok:
        raise SystemExit("did not meet criteria")
