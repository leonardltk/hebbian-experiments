"""Local files only. All tracking uses decoded pixels on a 30 Hz presentation clock."""

import subprocess
from contextlib import contextmanager
from math import cos, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FPS = 30
W, H = 640, 480
MARKER = "ff6646"
MAX_SECONDS = 20


@contextmanager
def encode(path, size, *, fps=FPS, audio=None):
    """Stream a bounded number of RGB frames into an H.264 movie."""
    w, h = size
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        *(
            ["-an"]
            if audio is None
            else ["-i", str(audio), "-c:a", "aac", "-b:a", "160k"]
        ),
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            yield lambda image: proc.stdin.write(image.tobytes())
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise ValueError("FFmpeg could not encode the video.")
        finally:
            if proc.poll() is None:
                proc.kill()


def point(t):
    """Original looping choreography. Not called by tracking or planning."""
    a = 2 * pi * t / 12
    b = a - 0.17 * sin(2 * a) + 0.04 * sin(a)
    x = 0.75 * sin(2 * b)
    y = 0.72 * sin(3 * b + 0.3) + 0.10 * cos(b)
    return round(W * (1 + x) / 2), round(H * (1 - y) / 2)


def synthesize(path):
    y, x = np.mgrid[0:H, 0:W]
    glow = np.exp(-((x - W * 0.65) ** 2 + (y - H * 0.48) ** 2) / 78000)
    base = Image.fromarray(
        (np.array([12, 16, 41]) + glow[:, :, None] * [33, 28, 63]).astype("uint8")
    )
    grid = ImageDraw.Draw(base)
    for i in range(0, W, 40):
        for j in range(0, H, 40):
            grid.ellipse((i - 1, j - 1, i + 1, j + 1), fill="#55567d")
    for i, j in ((53, 69), (543, 97), (572, 376), (91, 409), (195, 145), (455, 350)):
        grid.polygon(
            [
                (i - 6, j),
                (i - 1, j - 2),
                (i, j - 8),
                (i + 1, j - 2),
                (i + 6, j),
                (i + 1, j + 2),
                (i, j + 8),
                (i - 1, j + 2),
            ],
            fill="#a398ff",
        )
    with encode(path, (W, H)) as write:
        for n in range(12 * FPS):
            image = base.copy()
            draw = ImageDraw.Draw(image, "RGBA")
            t = n / FPS
            for j in range(43, 0, -1):
                px, py = point(t - j / FPS)
                r = (44 - j) * 0.28
                draw.ellipse(
                    (px - r, py - r, px + r, py + r), fill=(167, 133, 254, 4 * (44 - j))
                )
            px, py = point(t)
            for r in (42, 34, 27):
                draw.ellipse((px - r, py - r, px + r, py + r), fill=(253, 112, 103, 25))
            r = 26 + 5 * cos(4 * pi * t)
            draw.ellipse(
                (px - r, py - r, px + r, py + r), outline=(255, 198, 120, 170), width=2
            )
            draw.ellipse(
                (px - 17, py - 17, px + 17, py + 17),
                fill="#" + MARKER,
                outline="#ffd797",
                width=2,
            )
            draw.ellipse((px - 8, py - 8, px - 2, py - 2), fill="#fff6e8")
            write(image)


def frames(path: Path):
    if not path.is_file() or path.suffix.lower() not in {
        ".mp4",
        ".mov",
        ".m4v",
        ".webm",
        ".mkv",
    }:
        raise ValueError("Supply a local MP4, MOV, M4V, WebM or MKV file.")
    if path.stat().st_size > 150_000_000:
        raise ValueError("Clip exceeds 150 MB.")
    # Resample by timestamps, including variable frame rates. Preserve display aspect.
    vf = (
        f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease:reset_sar=1,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
    )
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm",
            "-threads",
            "2",
            "-i",
            str(path.resolve()),
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-frames:v",
            str(FPS * MAX_SECONDS + 1),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
        timeout=35,
    )
    raw = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, H, W, 3)
    if not 2 * FPS <= len(raw) <= MAX_SECONDS * FPS:
        raise ValueError(f"Use 2 to {MAX_SECONDS} seconds of video.")
    return raw


def center(frame, color):
    # Reject dispersed matches instead of steering to a false midpoint.
    matches = np.ones(frame.shape[:2], dtype=bool)
    for i, c in enumerate(color):
        plane = frame[:, :, i]
        matches &= (plane >= max(0, int(c) - 48)) & (plane <= min(255, int(c) + 48))
    y, x = np.nonzero(matches)
    if not 40 <= len(x) <= 11000:
        return [np.nan, np.nan]
    if (
        np.ptp(x) > 130
        or np.ptp(y) > 130
        or len(x) < 0.32 * (int(np.ptp(x)) + 1) * (int(np.ptp(y)) + 1)
    ):
        return [np.nan, np.nan]
    return [x.mean(), y.mean()]


def track(raw, hex_color):
    color = bytes.fromhex(hex_color.lstrip("#"))
    if len(color) != 3:
        raise ValueError("Use a six-digit RGB marker colour.")
    xy = np.array([center(frame, color) for frame in raw], dtype=float)
    good = np.isfinite(xy[:, 0])
    indices = np.flatnonzero(good)
    if good.mean() < 0.95 or not good[0] or not good[-1] or np.diff(indices).max() > 4:
        raise ValueError(
            f"One compact marker required, visible in first/last and 95% of frames. Found {good.sum()}/{len(good)}. Longest allowed gap is 3 frames."
        )
    for axis in xy.T:
        axis[~good] = np.interp(np.flatnonzero(~good), indices, axis[good])
    if np.linalg.norm(np.diff(xy, axis=0), axis=1).max() > 48:
        raise ValueError(
            "Marker jumps over 48 pixels in a frame. Use a slower, uncut shot."
        )
    if np.ptp(xy, axis=0).max() < 60:
        raise ValueError("Marker movement spans less than 60 pixels.")
    # Symmetric, zero-phase smoothing avoids adding delay.
    smooth = np.stack(
        [
            np.convolve(
                np.pad(axis, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid"
            )
            for axis in xy.T
        ],
        axis=1,
    )
    return xy, good, smooth
