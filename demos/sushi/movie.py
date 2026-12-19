"""Render a saved MuJoCo state sequence or follow a local, newly launched RUA run."""

import argparse
import json
import subprocess
import time
from contextlib import contextmanager
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from kitchen import ROOT, build, mj, np
from measure import read, score

BG = "#0c181c"
INK = "#f3f4e8"
DIM = "#99b4b7"
SEA = "#6fe4bf"
RED = "#ff8465"
GOLD = "#ffc866"
RULE = "#304347"
FPS = 25
WIDTH, HEIGHT = 1280, 720
VW, VH = 936, 544


@lru_cache
def font(size, index=2):
    return ImageFont.truetype(
        "/System/Library/Fonts/Avenir Next.ttc", size, index=index
    )


def scene_camera(row):
    c = mj.MjvCamera()
    t = row["t"]
    # Only the virtual camera changes at cuts. Poses are the sampled plant states.
    if t < 1.25:
        p = [0.172, 0, 0.132, 0.62, 112, -25]
    elif t < 4.4:
        p = [0.280, 0, 0.066, 0.245, 96, -16]
    elif t < 6.45:
        p = [0.174, 0, 0.127, 0.56, 111, -24]
    elif t < 10.5:
        p = [0.185, 0, 0.065, 0.240, 127, -31]
    elif t < 18.45:
        p = [0.240, 0, 0.095, 0.364, 96, -20]
    else:
        p = [0.276, 0, 0.073, 0.258, 102, -17]
    c.lookat[:], c.distance, c.azimuth, c.elevation = p[:3], *p[3:]
    return c


def frame(renderer, m, d, rows, miss=False, live=False, verdict=None):
    row = rows[-1]
    t = row["t"]
    d.qpos[:] = row["q"]
    mj.mj_fwdPosition(m, d)
    renderer.update_scene(d, camera=scene_camera(row))
    pic = Image.new("RGB", (WIDTH, HEIGHT), BG)
    pic.paste(Image.fromarray(renderer.render()), (24, 91))
    draw = ImageDraw.Draw(pic)

    def text(x, y, s, size=20, color=INK, index=2, anchor="lm"):
        draw.text((x, y), s, font=font(size, index), anchor=anchor, fill=color)

    def rule(x, y, w):
        draw.line((x, y, x + w, y), fill=RULE, width=1)

    text(26, 44, "Roll & fold", 38, INK, 0)
    text(
        266,
        46,
        "SO-101    /    RUA + MuJoCo    /    "
        + ("live trace" if live else "trace replay"),
        20,
        DIM,
    )
    text(
        1250,
        46,
        ("6 mm offset" if miss else "Aligned grasp") + f"    •    {t:04.1f} s",
        21,
        RED if miss else SEA,
        2,
        "rm",
    )
    contacts = int(row["fixed"]) + int(row["moving"])
    color = (DIM, RED, SEA)[contacts]
    x = 989
    text(x, 109, "JAW CONTACT", 16, DIM, 0)
    for j, k in enumerate(["fixed", "moving"]):
        cx = x + j * 125
        draw.ellipse((cx, 140, cx + 14, 154), fill=color if row[k] else RULE)
        text(cx + 22, 147, k.capitalize(), 20, color if row[k] else DIM)
    rule(x, 183, 255)
    turn = np.degrees(2 * np.arctan2(row["q"][8], row["q"][6]))
    offset = row["rice"][0] - rows[0]["rice"][0]
    dx = row["tab"][0] - rows[0]["tab"][0]
    angle = sum(row["deg"])

    def pair(y, label, value, hue):
        text(x, y, label, 16, DIM, 0)
        text(x, y + 40, value, 31, hue, 2)

    def dec(v):
        return f"{v:.1f}" if abs(v) > 0.049 else "0.0"

    pair(216, "FILLING TRAVEL  /  X", dec(offset) + " mm", INK)
    pair(310, "FILLING ROTATION", dec(turn) + "°", INK)
    pair(404, "TAB TRAVEL  /  X", dec(dx) + " mm", GOLD)
    pair(498, "MAT BEND  /  TWO HINGES", dec(angle) + "°", SEA)

    # A sampled X-Z plot of the tab with board height as its baseline.
    def xy(p):
        return (x + 8 + (p[0] - 154) * 1.43, 625 - (p[2] - 32) * 0.59)

    text(1240, 559, "X / Z", 13, DIM, 0, "rm")
    rule(x, 625, 255)
    path = [xy(r["tab"]) for r in rows]
    if len(path) > 1:
        draw.line(path, fill=GOLD, width=3)
    px, py = path[-1]
    draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=GOLD)
    if verdict is not None:
        name, subtitle = (
            (
                "PASS",
                "The arm is clear. The mat still touches the filling above and below.",
            )
            if verdict
            else ("FAILED", "The measured grasp and fold did not pass all checks.")
        )
    elif t < 4.4:
        name, subtitle = (
            "01   ROLL",
            "Closed fingers roll the rigid filling toward the crease.",
        )
    elif t < 10.5:
        name, subtitle = (
            "02   GRASP",
            "The arm aims 6 mm off the planned grip."
            if miss
            else "The fingers close on the red pull tab.",
        )
    elif t < 18.45:
        name, subtitle = (
            "03   FOLD",
            "The arm follows the arc. Watch which fingers touch the tab."
            if miss
            else "The arm sweeps the tab over the rigid filling.",
        )
    else:
        name, subtitle = (
            "04   RELEASE",
            "The controller returns to its holding position.",
        )
    text(26, 678, name, 22, RED if miss else SEA, 0)
    text(232, 678, subtitle, 21, INK, 5)
    return pic


@contextmanager
def encoder(out, live):
    video = [
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
    ]
    if live:
        args = [
            "ffplay",
            "-nostats",
            "-loglevel",
            "error",
            "-autoexit",
            "-window_title",
            "SO-101 | RUA simulation",
            *video,
            "-i",
            "pipe:0",
        ]
    else:
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            *video,
            "-i",
            "pipe:0",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-threads",
            "3",
            "-movflags",
            "+faststart",
            str(out / "replay.mp4"),
        ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
            if proc.wait(timeout=15) != 0:
                raise RuntimeError("Player or encoder failed")


def stream(out):
    # Never block, subscribe to or command the controller. Only follow the local trace.
    rows = []
    pos = 0
    deadline = time.monotonic() + 110
    for _ in range(6000):
        if time.monotonic() > deadline:
            break
        if (out / "trace.jsonl").exists():
            with (out / "trace.jsonl").open() as f:
                f.seek(pos)
                for line in f:
                    if not line.endswith("\n"):
                        break
                    pos += len(line)
                    rows.append(json.loads(line))
        if rows:
            yield rows
        if (out / "summary.json").exists():
            return
        time.sleep(0.012)
    raise TimeoutError("No completed simulation in viewer window")


def render(out, live=False, stills=False):
    edge = 0.174
    if not live:
        config = json.loads((out / "config.json").read_text())
        edge = config.get("edge_mm", 164) / 1000
    m, d = build(filling_dx=0.030, edge=edge)
    with mj.Renderer(m, VH, VW) as renderer:
        if live:
            with encoder(out, True) as writer:
                count = 0
                for rows in stream(out):
                    count += 1
                    miss = (
                        json.loads((out / "config.json").read_text())["offset_error_mm"]
                        != 0
                    )
                    writer.write(frame(renderer, m, d, rows, miss, True).tobytes())
                final = frame(
                    renderer, m, d, rows, miss, True, score(rows)["passed"]
                ).tobytes()
                for _ in range(FPS * 2):
                    writer.write(final)
                print(
                    f"Viewer consumed {len(rows)} samples in {count} frames.",
                    flush=True,
                )
            return
        rows = read(out / "trace.jsonl")
        result = score(rows)
        config = json.loads((out / "config.json").read_text())
        if config["mode"] != "native":
            raise ValueError("Expected a RUA trace")
        miss = config["offset_error_mm"] != 0
        times_end = rows[-1]["t"]
        if stills:
            for t, name in [
                (0, "start"),
                (2.6, "roll"),
                (10.08, "grasp"),
                (13.8, "fold"),
                (times_end, "end"),
            ]:
                i = min(range(len(rows)), key=lambda i: abs(rows[i]["t"] - t))
                pic = frame(
                    renderer,
                    m,
                    d,
                    rows[: i + 1],
                    miss,
                    verdict=result["passed"] if t == times_end else None,
                )
                pic.save(out / (name + ".jpg"), quality=95)
            return
        with encoder(out, False) as writer:
            times = np.array([r["t"] for r in rows])
            for t in np.arange(0, times[-1], 1 / FPS):
                i = int(np.argmin(abs(times - t)))
                writer.write(frame(renderer, m, d, rows[: i + 1], miss).tobytes())
            final = frame(
                renderer, m, d, rows, miss, verdict=result["passed"]
            ).tobytes()
            for _ in range(2 * FPS):
                writer.write(final)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--stills", action="store_true")
    args = cli.parse_args()
    if not args.name.replace("-", "").isalnum():
        cli.error("run name must be letters, digits or dashes")
    render(ROOT / "artifacts" / args.name, args.live, args.stills)
