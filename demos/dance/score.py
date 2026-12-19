"""Score 50 Hz RUA controller positions at video timestamps, with no time warping."""

import gzip
import json
from pathlib import Path

import numpy as np

from movement import mj, model_path
from run_sim import dump
from video import FPS


def interp(times, sample_t, values):
    return np.column_stack([np.interp(times, sample_t, axis) for axis in values.T])


def tool_positions(q):
    model = mj.MjModel.from_xml_path(str(model_path()))
    data = mj.MjData(model)
    xyz = np.empty((len(q), 3))
    for row, sample in zip(xyz, q, strict=True):
        data.qpos[:5] = sample
        mj.mj_forward(model, data)
        row[:] = data.body("gripper_frame_link").xpos
    return xyz


def crossings(t, values, threshold, margin):
    """Linear crossing time, confirmed once clear of a small noise band."""
    side = 0
    candidate = None
    events = []
    v = values - threshold
    for i, x in enumerate(v):
        if i and ((v[i - 1] < 0 <= x) or (v[i - 1] > 0 >= x)):
            candidate = t[i - 1] - v[i - 1] * (t[i] - t[i - 1]) / (x - v[i - 1])
        if abs(x) >= margin:
            if side * x < 0 and candidate is not None:
                events.append((float(candidate), 1 if x > 0 else -1))
            side = np.sign(x)
    return events


def timing(t, target, sample_t, measured):
    # Use the source range for both thresholds. At most one match per direction
    # and event, within 0.75 s. Report every miss and unmatched crossing.
    events = []
    for i, names in enumerate([("left", "right"), ("down", "up")]):
        ref = target[:, i]
        width = np.ptp(ref)
        if width < 0.020:
            continue
        center = (np.max(ref) + np.min(ref)) / 2
        margin = max(0.002, 0.025 * width)
        source = crossings(t, ref, center, margin)
        actual = crossings(sample_t, measured[:, i], center, margin)
        for when, sign in source:
            label = names[int(sign > 0)]
            options = [
                (abs(observed - when), j)
                for j, (observed, direction) in enumerate(actual)
                if sign == direction and abs(observed - when) <= 0.75
            ]
            found = actual.pop(min(options)[1])[0] if options else None
            events.append(
                {
                    "direction": label,
                    "threshold_m": float(center),
                    "source_s": when,
                    "measured_s": found,
                    "error_ms": None if found is None else (found - when) * 1000,
                }
            )
        for when, sign in actual:
            events.append(
                {
                    "direction": names[int(sign > 0)],
                    "threshold_m": float(center),
                    "source_s": None,
                    "measured_s": when,
                    "error_ms": None,
                }
            )
    return sorted(
        events,
        key=lambda x: x["measured_s"] if x["source_s"] is None else x["source_s"],
    )


def read_cycles(folder):
    clock = json.loads((folder / "clock.json").read_text())
    state = [
        json.loads(line)
        for line in (folder / "feedback.jsonl").read_text().splitlines()
    ]
    # Check that the cached MJCF and the server agree on the location of the tool.
    check = np.array([row["xyz"] for row in state]) - tool_positions(
        [row["q"] for row in state]
    )
    discrepancy = float(np.linalg.norm(check, axis=1).max())
    if discrepancy > 0.0001:
        raise ValueError("MJCF and server tool positions disagree.")
    with gzip.open(folder / "cycles.jsonl.gz") as f:
        cycles = [json.loads(line) for line in f]
    start = clock["start_unix_ns"]
    stop = clock["job_return_s"]
    stamp = np.array([(int(row["capturedUnixNano"]) - start) / 1e9 for row in cycles])
    if not np.all(np.diff(stamp) > 0) or stamp[0] > 0 or stamp[-1] < stop:
        raise ValueError("Nonmonotonic or incomplete controller trace.")
    sl = slice(
        np.searchsorted(stamp, 0, side="right") - 1, np.searchsorted(stamp, stop) + 1
    )
    tt = stamp[sl]
    if any(row["feedbackFault"] for row in cycles[sl]) or np.diff(tt).max() > 0.10:
        raise ValueError("Controller fault or gap over 100 ms.")
    q = np.array([row["positions"] for row in cycles[sl]])
    xyz = tool_positions(q)
    grip = np.interp(tt, [r["t"] for r in state], [r["gripper"] * 1.5 for r in state])
    return tt, q, xyz, grip, discrepancy


def score(folder: Path):
    track = np.loadtxt(folder / "track.csv", delimiter=",", skiprows=1)
    t = track[:, 0]
    target = track[:, -2:]
    tt, q, xyz, grip, discrepancy = read_cycles(folder)
    if t[-1] > tt[-1] or np.ptp(q, axis=0).max() < 0.01:
        raise ValueError("Short or motionless trial.")
    measured = interp(t, tt, xyz[:, 1:])
    distance_mm = np.linalg.norm(target - measured, axis=1) * 1000
    events = timing(t, target, tt, xyz[:, 1:])
    matches = [e["error_ms"] for e in events if e["error_ms"] is not None]
    clock = json.loads((folder / "clock.json").read_text())
    run = json.loads((folder / "dance.json").read_text())
    record = run["steps"][0][0]["record"]
    summary = {
        "job": run["id"],
        "source_frames": len(t),
        "detected": int(track[:, 3].sum()),
        "duration_s": len(t) / FPS,
        "last_source_pts_s": float(t[-1]),
        "controller_samples": len(tt),
        "max_sample_interval_ms": float(np.diff(tt).max() * 1000),
        "model_check_max_mm": discrepancy * 1000,
        "admission_ms": (int(record["accepted_unix_nano"]) - clock["start_unix_ns"])
        / 1e6,
        "completed_s": clock["job_return_s"],
        "final_joint_error_rad": record["phase"]["achieved"]["joint_error_radians"],
        "travel_rad": np.ptp(q, axis=0).tolist(),
        "planar_rmse_mm": float(np.mean(distance_mm**2) ** 0.5),
        "planar_p95_mm": float(np.percentile(distance_mm, 95)),
        "planar_max_mm": float(np.max(distance_mm)),
        "source_crossings": sum(e["source_s"] is not None for e in events),
        "matched": len(matches),
        "extra_crossings": sum(e["source_s"] is None for e in events),
        "timing_mae_ms": float(np.mean(np.abs(matches))) if matches else None,
        "timing_bias_ms": float(np.mean(matches)) if matches else None,
        "timing_max_abs_ms": float(np.max(np.abs(matches))) if matches else None,
        "crossings": events,
    }
    dump(folder / "metrics.json", summary)
    np.savetxt(
        folder / "measured.csv",
        np.c_[tt, q, grip, xyz],
        delimiter=",",
        header="time_s,pan,lift,elbow,flex,roll,gripper_rad,x_m,y_m,z_m",
        comments="",
        fmt="%.9f",
    )
    np.savetxt(
        folder / "comparison.csv",
        np.c_[t, target, measured, distance_mm],
        delimiter=",",
        header="time_s,source_y_m,source_z_m,measured_y_m,measured_z_m,error_mm",
        comments="",
        fmt="%.8f",
    )
    timing_label = (
        f"{summary['timing_mae_ms']:.0f} ms mean absolute error"
        if matches
        else "timing unavailable"
    )
    print(
        f"{len(matches)}/{summary['source_crossings']} crossings matched, {timing_label}, {summary['planar_rmse_mm']:.1f} mm planar RMSE.",
        flush=True,
    )
    return summary
