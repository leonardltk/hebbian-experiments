"""One command for a fresh redraw. Only draw.py opens the private simulator."""

import argparse
import json
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime

import numpy as np

from planner import HERE
from replay import Replay
from score import length, measured, physical, read, vision, write
from screen import RobotView, compare, watch
from stereo import track

RATE = 15


@contextmanager
def viewer(headless):
    params = [
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x720",
        "-framerate",
        str(RATE),
    ]
    if headless:
        command = ["ffmpeg", *params, "-i", "-", "-f", "null", "-"]
    else:
        command = [
            "ffplay",
            *params,
            "-window_title",
            "Invisible Ink  /  SO-101",
            "-an",
            "-autoexit",
            "-i",
            "-",
        ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:

        def show(frame):
            process.stdin.write(frame.tobytes())

        try:
            yield show
        finally:
            try:
                process.stdin.close()
                process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                process.terminate()


def follow(case, rec, out, show, proc):
    arm = out / "arm"
    target = sum(length(np.array(p)) for p in rec["strokes"])
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"simulator exited early, see {out / 'run.log'}")
        if (arm / "identity.json").exists():
            break
        time.sleep(0.1)
    else:
        raise TimeoutError("waiting for private simulator")
    scene = Replay(arm, live=True)
    n = 0
    try:
        board = RobotView(case, scene)
        with (arm / "trace.jsonl").open() as log:
            extra = ""
            since = time.monotonic()
            for _ in range(160 * RATE):
                start = time.monotonic()
                done = proc.poll() is not None
                *lines, extra = (extra + log.read()).split("\n")
                scene.rows.extend(json.loads(s) for s in lines)
                scene.times.extend(row[0] for row in scene.rows[len(scene.times) :])
                if scene.rows:
                    frame = board.frame(
                        scene.times[-1],
                        min(board.distance / target, 1),
                        "02   RUA / MuJoCo LIVE",
                    )
                    show(frame)
                    n += 1
                    if n % 75 == 0:
                        frame.save(out / "during.jpg", quality=90)
                if done:
                    if proc.returncode != 0:
                        raise RuntimeError(f"motion failed, see {out / 'run.log'}")
                    break
                time.sleep(max(0, 1 / RATE - (time.monotonic() - start)))
            else:
                raise TimeoutError("live display limit exceeded")
            print(
                f"Rendered {n} simulator frames from {len(scene.rows)} logged states in {time.monotonic() - since:.1f}s"
            )
            (out / "display.json").write_text(
                json.dumps(
                    {
                        "frames": n,
                        "samples": len(scene.rows),
                        "seconds": round(time.monotonic() - since, 2),
                    }
                )
            )
    finally:
        scene.close()


def main(case, headless):
    folder = HERE / "artifacts" / case
    out = (
        HERE / "artifacts" / datetime.now().strftime("live-" + case + "-%Y%m%d-%H%M%S")
    )
    out.mkdir()
    print("New run", out, flush=True)
    rec = track(folder / "blank.mp4", out / "recovered.json")
    with viewer(headless) as show:
        start = time.monotonic()
        for i, frame in enumerate(
            watch(case, folder / "blank.mp4", rec, skip=2, rate=RATE)
        ):
            time.sleep(max(0, start + i / RATE - time.monotonic()))
            show(frame)
        # Leave the source available for re-scoring, not motion planning.
        with (out / "run.log").open("w") as log:
            command = [
                sys.executable,
                "-B",
                str(HERE / "draw.py"),
                str(out / "recovered.json"),
                str(out / "arm"),
            ]
            proc = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, cwd=HERE
            )
            try:
                follow(case, rec, out, show, proc)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=15)
        # Open the answer only after the robot has stopped.
        ref = read(folder, "reference")
        v = vision(ref, rec)
        write(out / "vision.json", v)
        arm = out / "arm"

        score = physical(ref, measured(arm))
        status = read(arm, "result")
        score["completed_holding"] = (
            status["phase"] == {"state": "completed"} and status["mode"] == "holding"
        )
        score["pass"] &= score["completed_holding"]
        write(arm / "score.json", score)
        if (
            not score["pass"]
            or v["false_contact"]
            or v["missed_contact"]
            or v["xy_mm"]["rms"] >= 0.5
        ):
            raise RuntimeError("Inspect the output, one or more checks failed")
        still = compare(case, rec, score, arm)
        still.save(out / "compare.png")
        for _ in range(4 * RATE):
            show(still)
            time.sleep(1 / RATE)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["fish", "word", "plane"])
    parser.add_argument(
        "--headless", action="store_true", help="rehearse without opening a window"
    )
    args = parser.parse_args()
    main(args.case, args.headless)
