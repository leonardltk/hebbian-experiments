"""Original synthetic pen footage. Only the H.264 file goes to the tracker."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from stereo import BASE, DEPTH, FOCAL, FPS, LEFT_CX, RIGHT_CX, H, W


def sample_path(path, spacing):
    a = np.array(path, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    s = np.linspace(0, t[-1], max(2, 1 + math.ceil(t[-1] / spacing)))
    return np.column_stack([np.interp(s, t, p) for p in a.T])


def motion(paths):
    here = np.array(paths[0][0], dtype=float)
    rows = [[*here, 10.0]] * 6
    for i, path in enumerate(paths):
        start = np.array(path[0])
        if i:
            n = max(5, math.ceil(np.linalg.norm(start - here) / 3.6))
            rows.extend(
                [
                    [*(here + (start - here) * (0.5 - 0.5 * np.cos(np.pi * t))), 10.0]
                    for t in np.linspace(0, 1, n + 1)
                ]
            )
        rows.extend([[*start, z] for z in (8.0, 5.0, 3.0)])
        rows.extend([[*p, 0.0] for p in path])
        here = np.array(path[-1])
        rows.extend([[*here, z] for z in (3.0, 5.0, 8.0, 10.0)])
    rows.extend([[*here, 10.0]] * 6)
    return np.array(rows)


def nib(camera, xyz, angle, blank, hide):
    # Draw a tilted pen, brass ferrule, and spherical red tracking bead.
    eye, cx = camera
    x, y, z = xyz

    def project(l):
        X = x + l * math.cos(angle)
        Y = y + l * math.sin(angle)
        scale = FOCAL / (DEPTH - z - 0.74 * l)
        return np.array([cx + (X - eye) * scale, H / 2 + Y * scale]) * 2

    p = project(0)
    axis = project(90) - p
    axis /= np.linalg.norm(axis)
    n = np.array([axis[1], -axis[0]])
    img = blank.copy()
    d = ImageDraw.Draw(img)
    shadow = np.array([9 + z * 1.2, 12 + z * 1.7])
    d.line(
        [tuple(p + shadow), tuple(project(90) + shadow * 4)], fill="#e4e2dc", width=54
    )

    def band(a, b, lo, hi, color):
        d.polygon(
            [
                tuple(v)
                for v in [
                    p + a * axis + lo * n,
                    p + a * axis + hi * n,
                    p + b * axis + hi * n,
                    p + b * axis + lo * n,
                ]
            ],
            fill=color,
        )

    d.polygon(
        [tuple(p), tuple(p + 74 * axis + 27 * n), tuple(p + 74 * axis - 27 * n)],
        fill="#9c7a55",
    )
    d.polygon(
        [tuple(p), tuple(p + 74 * axis + 19 * n), tuple(p + 74 * axis - 10 * n)],
        fill="#e8bf83",
    )
    band(62, 1200, -32, 32, "#102d3b")
    band(62, 1200, -27, 18, "#135770")
    band(62, 1200, -21, -13, "#41859a")
    for i in (66, 80, 248):
        band(i, i + 7, -32, 32, "#f9bf51")
        band(i, i + 7, -19, -9, "#ffe7a2")
    for i in range(104, 233, 12):
        band(i, i + 3, -30, 30, "#143e50")
    rad = 2 * 2.35 * FOCAL / (DEPTH - z)
    d.ellipse(
        [*np.round(p - rad), *np.round(p + rad) - 1],
        fill="#e31e38" if not hide else "#303845",
    )
    return img.resize((W, H), Image.Resampling.LANCZOS)


def make(case, out):
    if case == "calibration":
        paths = [
            sample_path([(-44, 22), (-44, -22), (42, -22)], 1.8),
            sample_path([(-30, 6), (28, 19)], 1.8),
        ]
        hidden = {20}
    else:
        from examples import samples

        paths = samples(case)
        hidden = {24, 52}
    out.mkdir(parents=True, exist_ok=False)
    rows = motion(paths)
    truth = {
        "xyz": rows.tolist(),
        "down": (rows[:, 2] == 0).tolist(),
        "strokes": [np.asarray(p).tolist() for p in paths],
        "hidden": sorted(hidden),
    }
    (out / "reference.json").write_text(json.dumps(truth) + "\n")
    blank = Image.new("RGB", (2 * W, 2 * H), "#faf9f4")
    dr = ImageDraw.Draw(blank)
    for x in range(W % 70, 2 * W, 70):
        for y in range(H % 70, 2 * H, 70):
            dr.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#b8cbc9")
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{2 * W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "blank.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i, row in enumerate(rows):
            pair = Image.new("RGB", (2 * W, H))
            for j, cam in enumerate([(-BASE / 2, LEFT_CX), (BASE / 2, RIGHT_CX)]):
                view = nib(
                    cam,
                    row,
                    -0.99 + 0.12 * math.sin(i * 0.045),
                    blank,
                    i in hidden and j == 0,
                )
                pair.paste(view, (j * W, 0))
            proc.stdin.write(pair.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError("video encode failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["calibration", "fish", "word", "plane"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    make(args.case, args.directory)
