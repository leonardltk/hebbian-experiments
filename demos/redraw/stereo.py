"""Recover independent stroke paths from pixels in a blank-sheet stereo movie.

Both cameras look straight down. Coordinates are in mm, right and down from
sheet centre, positive height towards the cameras. No path or timing hints.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

W, H, FPS = 640, 400, 30
FOCAL, BASE, DEPTH = 1050.0, 144.0, 300.0  # px, mm, mm to grounded marker centre
# The views are cropped to the same area on the sheet (zero disparity at z=0).
LEFT_CX = W / 2 - FOCAL * BASE / (2 * DEPTH)
RIGHT_CX = W - LEFT_CX
MAX_FRAMES = FPS * 30
PRESS, RELEASE = 1.3, 2.4


def video(path):
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-loglevel",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            timeout=10,
        )
    )["streams"][0]
    if (meta["width"], meta["height"], meta["r_frame_rate"]) != (W * 2, H, f"{FPS}/1"):
        raise ValueError("expected calibrated 1280x400, 30 fps stereo input")
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-threads",
        "2",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    size = W * 2 * H * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            for _ in range(MAX_FRAMES + 1):
                raw = proc.stdout.read(size)
                if not raw:
                    break
                if len(raw) != size:
                    raise ValueError("short RGB frame")
                yield Image.frombytes("RGB", (W * 2, H), raw)
            else:
                raise ValueError("movie too long")
        finally:
            proc.stdout.close()
            if proc.wait(timeout=5) != 0:
                raise ValueError("ffmpeg decode failed")


def locate(view):
    # Only the red nib marker. Reject low-confidence, diffuse or competing blobs.
    a = np.asarray(view)
    r, g, b = a.transpose(2, 0, 1)
    y, x = np.nonzero((r > 165) & (g < 80) & (b < 105))
    if not 85 <= len(x) <= 500 or np.ptp(x) > 26 or np.ptp(y) > 26:
        return None
    return (x.mean() + 0.5, y.mean() + 0.5)


def observe(frame):
    if frame.size != (2 * W, H):
        raise ValueError("wrong stereo dimensions")
    left = locate(frame.crop((0, 0, W, H)))
    right = locate(frame.crop((W, 0, W * 2, H)))
    if left is None or right is None or abs(left[1] - right[1]) > 1.5:
        return None
    u, v = left[0] - LEFT_CX, right[0] - RIGHT_CX
    if u <= v:
        return None
    d = FOCAL * BASE / (u - v)
    z = DEPTH - d
    if not -2 <= z <= 25:
        return None
    return [(u + v) * d / (2 * FOCAL), (left[1] + right[1] - H) * d / (2 * FOCAL), z]


def segment(observations):
    if not observations or len(observations) > MAX_FRAMES:
        raise ValueError("invalid observation count")
    points = np.array(
        [p if p is not None else [np.nan] * 3 for p in observations], dtype=float
    )
    missing = np.flatnonzero(np.isnan(points[:, 0]))
    for i in missing:
        # A one-frame dropout must be bracketed by consistent, nearby readings.
        if i == 0 or i == len(points) - 1:
            raise ValueError(f"unsafe tracking gap at frame {i}")
        a, b = points[i - 1], points[i + 1]
        # Fast travel has no ink. Only permit the larger displacement well
        # above the page, and never interpolate across a contact change.
        flying = min(a[2], b[2]) >= 5
        drawing = max(a[2], b[2]) <= PRESS
        if not (flying or drawing) or not np.linalg.norm(a - b) < (14 if flying else 7):
            raise ValueError(f"unsafe tracking gap at frame {i}")
        points[i] = (points[i - 1] + points[i + 1]) / 2
    if (
        not np.isfinite(points).all()
        or np.max(np.linalg.norm(np.diff(points, axis=0), axis=1), initial=0) > 9
    ):
        raise ValueError("discontinuous pen motion")
    contact = False
    flags = []
    strokes = []
    for x, y, z in points:
        if not contact and z <= PRESS:
            contact = True
            strokes.append([])
        elif z >= RELEASE:
            contact = False
        if contact:
            strokes[-1].append([round(x, 3), round(y, 3)])
        flags.append(contact)
    if not strokes or flags[0] or flags[-1] or any(len(s) < 3 for s in strokes):
        raise ValueError("incomplete or ambiguous strokes")
    return {
        "strokes": strokes,
        "down": flags,
        "xyz": points.round(3).tolist(),
        "interpolated": missing.tolist(),
    }


def track(movie, out):
    result = segment([observe(f) for f in video(movie)])
    out.write_text(json.dumps(result) + "\n")
    print(
        f"{len(result['down'])} frames, {len(result['strokes'])} strokes, interpolated {result['interpolated']}"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    track(args.movie, args.output)
