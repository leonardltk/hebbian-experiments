"""Reconcile the saved demo evidence without starting RUA or making network calls."""

import gzip
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from score import interp, timing, tool_positions
from video import FPS, frames

ROOT = Path(__file__).resolve().parent / "artifacts"


def read(folder, file):
    return json.loads((folder / file).read_text())


def verify(name, clip):
    f = ROOT / name
    m = read(f, "metrics.json")
    start = read(f, "clock.json")["start_unix_ns"]
    for file, mode in [
        ("identity.json", "disabled"),
        ("final.json", "holding"),
        ("disabled.json", "disabled"),
    ]:
        state = read(f, file)
        (a,) = state["arms"]
        assert state["robot"] == "so101-mujoco" and a["arm"] == "arm"
        assert a["mode"] == mode and not (
            a["active_trip"] or a["fault"] or a["interlocks"]
        )
    for job in ("opening", "dance", "return"):
        record = read(f, job + ".json")
        assert record["phase"]["state"] == "completed"
        if job == "dance":
            assert record["id"] == m["job"]
            checkpoints = record["steps"][0][0]["record"]["checkpoints"]
            poses = np.loadtxt(f / "poses.csv", delimiter=",", skiprows=1)
            assert len(checkpoints) == len(poses) - 1
    lines = (f / "server.log").read_text().splitlines()
    (summary,) = [json.loads(line) for line in lines if line.startswith('{"arm":')]
    assert not (
        summary["tripped"]
        or summary["overruns"]
        or summary["trace"]["dropped"]
        or summary["trace"]["error"]
    )
    with gzip.open(f / "cycles.jsonl.gz") as stream:
        data = [json.loads(line) for line in stream]
    assert len(data) == summary["trace"]["written"]
    assert not any(r["feedbackFault"] for r in data)
    measured = np.loadtxt(f / "measured.csv", delimiter=",", skiprows=1)
    t = measured[:, 0]
    times = np.array([(int(r["capturedUnixNano"]) - start) / 1e9 for r in data])
    ok = (times >= t[0]) & (times <= t[-1])
    np.testing.assert_allclose(times[ok], t, atol=1e-9)
    q = np.array([r["positions"] for r in data])[ok]
    np.testing.assert_allclose(q, measured[:, 1:6], atol=1e-9)
    xyz = tool_positions(q)
    np.testing.assert_allclose(xyz, measured[:, -3:], atol=1e-9)
    assert np.min(np.ptp(q, axis=0)) > 0.05
    src = np.loadtxt(f / "track.csv", delimiter=",", skiprows=1)
    assert np.all(src[:, 3]) and len(src) == m["source_frames"]
    np.testing.assert_allclose(src[:, 0], np.arange(len(src)) / FPS, atol=1e-8)
    xy = src[:, 1:3]
    smooth = np.stack(
        [
            np.convolve(
                np.pad(a, 2, mode="edge"), np.array([1, 2, 4, 2, 1]) / 10, mode="valid"
            )
            for a in xy.T
        ],
        axis=1,
    )
    target = (smooth - [320, 240]) * [0.00045, -0.00045] + [0, 0.212]
    np.testing.assert_allclose(target, src[:, -2:], atol=6e-9)
    delta = interp(src[:, 0], t, xyz[:, 1:]) - target
    rmse = np.sqrt(np.mean(np.sum(delta**2, axis=1))) * 1000
    assert abs(rmse - m["planar_rmse_mm"]) < 0.0001
    events = timing(src[:, 0], src[:, -2:], t, xyz[:, 1:])
    assert (
        events == m["crossings"]
        and m["matched"] == m["source_crossings"]
        and m["extra_crossings"] == 0
    )
    mae = np.mean([abs(e["measured_s"] - e["source_s"]) for e in events]) * 1000
    assert abs(mae - m["timing_mae_ms"]) < 0.0001
    raw = frames(ROOT / clip)
    assert hashlib.sha256(raw).hexdigest() == read(f, "source.json")["decoded_sha256"]
    movie = f / "preview.mp4"
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
                movie,
            ],
            timeout=15,
        )
    )
    video = info["streams"][0]
    assert (
        video["width"],
        video["height"],
        video["codec_name"],
        video["r_frame_rate"],
    ) == (1440, 900, "h264", "30/1")
    assert (
        int(video["nb_read_frames"]) == len(src)
        and abs(float(video["duration"]) - len(src) / FPS) < 0.001
    )
    # Decode the actual encoded source panel at 1 Hz. Compare against the corresponding input frames.
    decoded = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            movie,
            "-vf",
            r"select=not(mod(n\,30)),crop=640:480:64:165:exact=1",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        timeout=15,
    )
    panel = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 480, 640, 3)
    rgb_error = np.mean(np.abs(panel.astype(float) - raw[::FPS]))
    assert rgb_error < 5
    print(
        f"PASS {name}  {len(raw)} frames, {len(t)} controller samples, {len(events)} matches, {mae:.2f} ms MAE, {rmse:.2f} mm RMSE, source panel RGB MAE {rgb_error:.2f}/255. Three jobs completed, returned, disabled, no trip, no dropped cycles."
    )
    return m


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    ref = verify("reference", "comet.mp4")
    show = verify("show", "show/comet.mp4")
    verify("alternate", "ribbon.mp4")
    assert (ROOT / "reference/track.csv").read_bytes() == (
        ROOT / "show/track.csv"
    ).read_bytes()
    print(
        "Identical source trajectories. Mean absolute timing error decreased by %.1f%%."
        % (100 * (1 - show["timing_mae_ms"] / ref["timing_mae_ms"]))
    )
