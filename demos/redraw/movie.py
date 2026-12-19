"""Encode a fast, labelled summary from saved motion, without a simulator server."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from lifts import compare_lifts
from replay import Replay
from score import read
from screen import RobotView, compare, watch
from stereo import FPS


def sequence(case, folder, film):
    src = folder / case
    arm = src / "arm"
    rec = read(src, "recovered")
    result = read(arm, "score")
    if not result["pass"]:
        raise ValueError("inspect failed test before making a clip")
    for i, im in enumerate(watch(case, src / "blank.mp4", rec, skip=4)):
        if i == 56:
            im.save(src / "tracking.jpg", quality=94)
        film.write(im.tobytes())
    for _ in range(12):
        film.write(im.tobytes())
    if case == "fish":
        compare_lifts(case)
        with Image.open(src / "lifts.png") as control:
            for _ in range(3 * FPS):
                film.write(control.tobytes())
    replay = Replay(arm)
    try:
        board = RobotView(case, replay)
        speed = 5
        times = np.arange(replay.times[0], replay.times[-1] + speed / FPS, speed / FPS)
        for i, t in enumerate(times):
            f = i / (len(times) - 1)
            im = board.frame(t, f, f"02   RUA / MuJoCo REPLAY    {speed}×")
            if i == len(times) // 3:
                im.save(src / "tracing.jpg", quality=94)
            film.write(im.tobytes())
    finally:
        replay.close()
    still = compare(case, rec, result, arm)
    still.save(src / "compare.png")
    for _ in range(2 * FPS + 12):
        film.write(still.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", choices=["fish", "plane", "word"])
    args = parser.parse_args()
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for name in args.cases:
            print(name, flush=True)
            sequence(name, Path("artifacts").resolve(), proc.stdin)
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError("ffmpeg failed")
