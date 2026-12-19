"""Sample physical contacts and positions. Auditing does not affect motion."""

import json
from itertools import groupby
from pathlib import Path

from kitchen import HAND, JAW, X, mj, np


def sample(m, d):
    pairs = set()
    tab = []
    nudged = False
    forces = [0.0, 0.0]
    collisions = []
    for idx, c in enumerate(d.contact):
        if c.dist > 0 or c.efc_address < 0:
            continue
        g, h = c.geom
        a, b = m.geom(g).name, m.geom(h).name
        ba, bb = m.body(m.geom_bodyid[g]).name, m.body(m.geom_bodyid[h]).name
        pairs.add(tuple(sorted([a or ba, b or bb])))
        if "tab" in (a, b):
            other = bb if a == "tab" else ba
            tab.append(other)
            if other in JAW:
                wrench = np.zeros(6)
                mj.mj_contactForce(m, d, idx, wrench)
                forces[JAW.index(other)] += wrench[0]
        if "rice" in (a, b) and (ba in JAW or bb in JAW):
            nudged = True
            continue
        if ba.startswith("arm_") != bb.startswith("arm_") and "tab" not in (a, b):
            collisions.append((a or ba, b or bb))

    def mm(x):
        return (x * 1000).round(4).tolist()

    return {
        "t": round(d.time, 5),
        "q": d.qpos.round(8).tolist(),
        "ctrl": d.ctrl.round(6).tolist(),
        "deg": np.degrees(d.qpos[:2]).round(4).tolist(),
        "tab": mm(d.geom("tab").xpos),
        "hand": mm(d.body(HAND).xpos),
        "rice": mm(d.geom("rice").xpos),
        "fixed": JAW[0] in tab,
        "moving": JAW[1] in tab,
        "lid": ("lid", "rice") in pairs,
        "base": ("base", "rice") in pairs,
        "other": collisions,
        "push": nudged,
        "jaw_N": np.round(forces, 4).tolist(),
    }


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def score(rows):
    if len(rows) < 2:
        raise ValueError("Missing samples")
    start, end = rows[0], rows[-1]
    dt = np.diff([r["t"] for r in rows])
    if min(dt) <= 0 or max(dt) > 0.05:
        raise ValueError("Unordered or incomplete trace")

    def held(r):
        return r["fixed"] and r["moving"] and min(r["jaw_N"]) > 0

    spans = [list(group) for state, group in groupby(rows, key=held) if state]
    grip = max(spans, key=lambda s: s[-1]["t"] - s[0]["t"], default=[])
    duration = grip[-1]["t"] - grip[0]["t"] if grip else 0
    lift = max([0] + [r["tab"][2] - start["tab"][2] for r in grip])
    early = (
        bool(grip)
        and abs(sum(grip[0]["deg"])) < 15
        and grip[0]["tab"][2] - start["tab"][2] < 15
    )
    angle = max((sum(r["deg"]) for r in grip), default=0)
    tail = [r for r in rows if r["t"] >= end["t"] - 0.8]
    release = all(
        not r["fixed"]
        and not r["moving"]
        and np.linalg.norm(np.subtract(r["hand"], r["tab"])) > 50
        for r in tail
    )
    dx = end["tab"][0] - start["tab"][0]
    settle = max(np.linalg.norm(np.subtract(r["tab"], end["tab"])) for r in tail)

    def turn(r):
        return float(np.degrees(2 * np.arctan2(r["q"][8], r["q"][6])))

    before = next((r for r in rows if held(r)), end)
    dx_roll = before["rice"][0] - start["rice"][0]
    rolled = turn(before) - turn(start)
    tests = {
        "rolled_first": any(r.get("push") and r["t"] < before["t"] for r in rows)
        and dx_roll < -20
        and rolled < -65,
        "no_later_push": not any(r.get("push") and r["t"] >= before["t"] for r in rows),
        "started_flat": abs(sum(start["deg"])) < 3,
        "held_through_fold": early and duration > 1.0 and lift >= 60 and angle >= 150,
        "crossed": dx >= 130,
        "folded": all(
            75 < r["deg"][0] < 105 and 160 < sum(r["deg"]) < 200 for r in tail
        ),
        "filling_between_panels": all(
            r["lid"]
            and r["base"]
            and X * 1000 < r["rice"][0] < X * 1000 + 42
            and abs(r["rice"][1]) < 15
            for r in tail
        ),
        "released_and_stable": release
        and settle < 2
        and tail[-1]["t"] - tail[0]["t"] > 0.74,
        "no_other_arm_contacts": not any(r["other"] for r in rows),
    }
    return {
        "passed": all(tests.values()),
        "tests": {k: bool(v) for k, v in tests.items()},
        "pre_grasp_delta_x_mm": round(dx_roll, 3),
        "pre_grasp_turn_y_deg": round(rolled, 2),
        "samples": len(rows),
        "seconds": round(end["t"] - start["t"], 3),
        "max_dt": round(float(max(dt)), 4),
        "longest_bilateral_s": round(duration, 3),
        "grip_intervals": len(spans),
        "held_lift_mm": round(lift, 2),
        "grip_start_deg": round(sum(grip[0]["deg"]), 2) if grip else None,
        "held_bend_deg": round(angle, 2),
        "tab_travel_x_mm": round(dx, 2),
        "hinge_deg": [round(v, 2) for v in end["deg"]],
        "bend_deg": round(sum(end["deg"]), 2),
        "final_800ms_min_clearance_mm": round(
            float(min(np.linalg.norm(np.subtract(r["hand"], r["tab"])) for r in tail)),
            2,
        ),
        "final_800ms_tab_drift_mm": round(float(settle), 3),
        "filling_delta_mm": np.subtract(end["rice"], start["rice"]).round(3).tolist(),
        "filling_turn_y_deg": round(turn(end), 2),
    }


def audit(out):
    s = score(read(out / "trace.jsonl"))
    (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s, indent=2))
    return s
