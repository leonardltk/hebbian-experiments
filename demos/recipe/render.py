"""Offline film from the actual measured states. No arm control or new simulations."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from bench import mj, np
from kitchen import kitchen
from pen import ORIGIN, PLANE, pen_model

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
W, H = 800, 600


def read(key, name):
    return json.loads((OUT / "run1" / key / (name + ".json")).read_bytes())


def view(m, d, renderer, row, kind, ink=None, angle=None):
    d.qpos[:] = row[1 if kind in ("copy", "source") else 2]
    mj.mj_forward(m, d)
    cam = mj.MjvCamera()
    if angle is None:
        angle = {
            "source": (157, -28, 0.31, 0.205, 0, 0.07),
            "copy": (180, -65, 0.225, 0.2, 0, 0.032),
            "stack": (155, -34, 0.40, 0.2, 0, 0.056),
            "final": (138, -24, 0.198, 0.205, 0, 0.036),
        }[kind]
    azimuth, elevation, distance, *look = angle
    cam.lookat[:] = look
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    renderer.update_scene(d, camera=cam)
    if ink is not None:
        for a, b in ink:
            g = renderer.scene.geoms[renderer.scene.ngeom]
            mj.mjv_initGeom(
                g,
                mj.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                a,
                np.eye(3).ravel(),
                np.array([0.006, 0.14, 0.16, 1], dtype=np.float32),
            )
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.00078, a, b)
            renderer.scene.ngeom += 1
    return Image.fromarray(renderer.render())


WIDTH, HEIGHT = 1440, 810
FPS = 20
PAPER = "#F5F3EB"
DARK = "#142E39"
MUTE = "#47636A"
ACCENT = "#00786F"
CORAL = "#D54F33"
RULE = "#CCD5D1"
COLORS = {"RICE": "#E2D0A4", "NORI": "#087954", "EGG": "#EFA61E", "TUNA": "#E84543"}
STAGES = ["source", "copy", "reveal", "stack", "final"]
DURATIONS = [[5, 7, 3.5, 10, 3], [3, 4, 3, 8, 3]]
TITLES = [
    "The ink is hidden. What did the pen write?",
    "The arm redraws the measured path.",
    "The hidden note and the copy",
    "One line means one layer.",
    "The stack matches the note.",
]


@lru_cache(None)
def font(size, style):
    if style == "mono":
        return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size)
    return ImageFont.truetype(
        "/System/Library/Fonts/Avenir Next.ttc",
        size,
        index={"bold": 0, "demi": 2, "normal": 5}[style],
    )


def txt(d, x, y, text, size=22, style="normal", fill=DARK, anchor="lt"):
    d.text((x, y), text, font=font(size, style), fill=fill, anchor=anchor)


def label(d, x, y, text, fill=MUTE):
    txt(d, x, y, text, 18, "mono", fill)


def chip(d, x, y, text, color=DARK):
    width = d.textlength(text, font=font(17, "mono"))
    d.rounded_rectangle((x, y, x + width + 34, y + 37), radius=18, fill=color)
    txt(d, x + 17, y + 10, text, 17, "mono", "#FFFFFF")


def stripe(d, x, y, width):
    d.line((x, y, x + width, y), fill=RULE, width=2)


def chart(d, positions, idx):
    label(d, 904, 187, "DECODER INPUT   /   100 Hz", ACCENT)
    txt(d, 904, 231, "Pen tip position", 35, "bold")
    txt(d, 904, 288, "Three coordinates per sample, in mm.", 22)
    for j, (lo, hi, color) in enumerate(
        [(-3, 84, ACCENT), (-3, 70, CORAL), (-1, 8, "#5A65A0")]
    ):
        y = 369 + j * 89
        txt(d, 904, y, "XYZ"[j], 24, "bold", color, "lm")
        stripe(d, 947, y + 33, 336)
        start = max(0, idx - 280)
        points = [
            (1282 - (idx - t) * 1.18, y + 32 - 64 * (positions[t][j] - lo) / (hi - lo))
            for t in range(start, idx + 1)
        ]
        if len(points) > 1:
            d.line(points, fill=color, width=3)
        x1, y1 = points[-1]
        d.ellipse((x1 - 5, y1 - 5, x1 + 5, y1 + 5), fill=color)
        txt(d, 1388, y, f"{positions[idx][j]:5.1f}", 22, "mono", DARK, "rm")
    stripe(d, 904, 620, 480)
    txt(d, 904, 647, "No camera, text or contact labels", 23, "demi")
    txt(d, 904, 692, f"{idx + 1:,} of {len(positions):,} samples", 21, "mono", MUTE)


def paint(copy, idx):
    last = None
    ink = []
    for _, _, (x, y, z), down in copy[: idx + 1]:
        if not down:
            last = None
            continue
        point = np.array(
            [ORIGIN[0] + y * 0.001, ORIGIN[1] + x * 0.001, PLANE + 0.00005]
        )
        if last is not None and np.linalg.norm(point - last) > 0.00013:
            ink.append((last, point))
        last = point
    return ink


def draw_copy(d, trace, idx):
    label(d, 904, 187, "SO-101   /   COPY", ACCENT)
    txt(d, 904, 230, "Measured ink", 35, "bold")
    txt(d, 904, 285, "Only nib contact makes a mark.", 22)
    d.rounded_rectangle((905, 337, 1385, 710), radius=14, fill="#E2EAE4")
    last = None
    for _, _, (x, y, z), down in trace[: idx + 1]:
        p = (959 + x * 4.6, 372 + y * 4.6)
        if down:
            if last:
                d.line([last, p], width=7, fill=ACCENT)
            d.ellipse((p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3), fill=ACCENT)
            last = p
        else:
            last = None
    d.ellipse(
        (p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9),
        fill=CORAL if down else PAPER,
        outline=CORAL,
        width=3,
    )


def reveal_frame(im, d, key, metrics):
    text = metrics["text"]
    error = metrics["reproduction"]["mean_mm"]
    for i, (name, caption) in enumerate(
        [("source", "ORIGINAL   /   REVEALED"), ("copy", "COPY   /   MEASURED")]
    ):
        x = 52 + i * 464
        label(d, x, 207, caption, ACCENT if i else DARK)
        img = Image.open(OUT / "run1" / key / (name + ".png")).resize(
            (438, 377), Image.Resampling.LANCZOS
        )
        im.paste(img, (x, 262))
    label(d, 1000, 207, "DECODED ORDER", ACCENT)
    for i, word in enumerate(text["decoded"]):
        y = 290 + i * 79
        d.ellipse((1000, y + 4, 1025, y + 29), fill=COLORS[word])
        txt(d, 1045, y, word, 37, "bold")
    stripe(d, 1000, 523, 370)
    txt(
        d,
        1000,
        552,
        f"{text['characters_correct']} / {text['characters_total']} letters",
        30,
        "bold",
        ACCENT,
    )
    txt(d, 1000, 610, f"{error:.3f} mm mean error", 24, "demi")
    txt(
        d,
        52,
        677,
        "Both sheets show simulated contact points. Error is measured between the two ink paths.",
        23,
        "normal",
        MUTE,
    )


def assembly(d, row, metrics, final):
    words = metrics["text"]["decoded"]
    label(d, 904, 187, "BOTTOM TO TOP   /   STACK ORDER", ACCENT)
    stage = row[1].split()
    active = (
        words.index(stage[0])
        if stage[0] in words
        else (3 if stage[0] in ["park", "rest"] else -1)
    )
    txt(d, 904, 226, "Sushi blocks", 35, "bold")
    for i, k in enumerate(words):
        y = 304 + 88 * i
        current = i == active
        d.rounded_rectangle(
            (904, y, 1384, y + 72), radius=12, fill=DARK if current else "#E7EAE3"
        )
        d.rounded_rectangle((920, y + 13, 963, y + 59), radius=6, fill=COLORS[k])
        txt(d, 985, y + 37, k, 26, "bold", PAPER if current else DARK, "lm")
        state = "placed" if active > i else stage[1] if current else "ready"
        txt(d, 1360, y + 37, state, 20, "mono", PAPER if current else MUTE, "rm")
    stripe(d, 904, 600, 480)
    if final:
        execution = metrics["execution"]
        txt(d, 904, 630, "3 / 3 layers verified", 29, "bold", ACCENT)
        txt(d, 904, 683, f"{execution['unused'].title()} stayed in its tray.", 22)
    else:
        txt(
            d,
            904,
            627,
            "Both fingers in contact" if row[3] else "No two-finger contact",
            24,
            "demi",
        )
        txt(d, 904, 680, "Free blocks under gravity. No welds.", 22, "normal", MUTE)


def film(key, case, stage, pm, km, renderer, indices):
    kind = STAGES[stage]
    m = pm if stage <= 1 else km
    d = mj.MjData(m)
    metrics = read(key, "result")
    if not metrics["end_to_end"]:
        raise RuntimeError("Replay requires a passing run")
    trace = read(key, kind if stage <= 1 else "stack")
    positions = read(key, "motion")
    for frame in indices:
        duration = DURATIONS[case][stage]
        progress = frame / (round(FPS * duration) - 1)
        idx = round(progress * (len(trace) - 1)) if stage < 4 else len(trace) - 1
        row = trace[idx]
        im = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
        dr = ImageDraw.Draw(im)
        chip(dr, 52, 25, "HEBBIAN   /   RECIPE IN MOTION")
        txt(
            dr,
            1388,
            44,
            "01    FIRST NOTE" if case == 0 else "02    HELD-OUT NOTE",
            20,
            "mono",
            ACCENT,
            "rm",
        )
        txt(dr, 52, 86, TITLES[stage], 48, "bold")
        if stage == 2:
            reveal_frame(im, dr, key, metrics)
        else:
            angle = None
            if stage == 4:
                angle = (
                    139 + progress * 12,
                    -24,
                    0.205 - progress * 0.018,
                    0.205,
                    0,
                    0.034,
                )
            picture = view(
                m,
                d,
                renderer,
                row,
                kind,
                paint(trace, idx) if stage == 1 else None,
                angle,
            )
            im.paste(picture, (52, 150))
            if stage == 0:
                chart(dr, positions, idx)
                chip(dr, 72, 170, "INK WITHHELD", ACCENT)
            if stage == 1:
                draw_copy(dr, trace, idx)
                chip(
                    dr,
                    72,
                    170,
                    "CONTACT" if row[3] else "PEN UP",
                    ACCENT if row[3] else DARK,
                )
            if stage >= 3:
                assembly(dr, row, metrics, stage == 4)
                chip(dr, 72, 170, "GRIPPER   /   CONTACT PHYSICS", ACCENT)
        stripe(dr, 52, 768, 1336)
        t = (sum(DURATIONS[case][:stage]) + duration * progress) / sum(DURATIONS[case])
        dr.line((52, 768, 52 + t * 1336, 768), fill=CORAL, width=4)
        txt(
            dr,
            52,
            788,
            "SO-101   /   MuJoCo replay   /   Synthetic writing and simulated props",
            17,
            "mono",
            MUTE,
            "lm",
        )
        speed = (len(trace) * (0.01 if stage < 2 else 0.02)) / duration
        caption = (
            f"{speed:.1f}x speed"
            if stage in (0, 1, 3)
            else ("Contact comparison" if stage == 2 else "Final state")
        )
        txt(dr, 1388, 788, caption, 17, "mono", DARK, "rm")
        yield im


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true")
    args = parser.parse_args()
    pm, km = pen_model(), kitchen()
    proc = None
    if not args.stills:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{WIDTH}x{HEIGHT}",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(OUT / "recipe.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for i, key in enumerate(["demo", "holdout"]):
            for stage, duration in enumerate(DURATIONS[i]):
                print(key, STAGES[stage], flush=True)
                with mj.Renderer(
                    pm if stage < 2 else km, height=H, width=W, max_geom=4000
                ) as r:
                    n = round(FPS * duration)
                    frames = [round(n * 0.65)] if args.stills else range(n)
                    for im in film(key, i, stage, pm, km, r, frames):
                        if args.stills:
                            im.save(
                                OUT / (key + "-" + STAGES[stage] + ".jpg"), quality=94
                            )
                        else:
                            proc.stdin.write(im.tobytes())
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
