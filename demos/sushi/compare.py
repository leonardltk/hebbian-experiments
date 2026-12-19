"""Render matched simulation times of the two recorded 22-job RUA runs."""

import subprocess

import numpy as np
from PIL import Image, ImageDraw

from kitchen import ROOT, build, mj
from measure import read
from movie import BG, DIM, FPS, GOLD, INK, RED, RULE, SEA, font, scene_camera
from verify import verify

W, H = 1600, 900


def panel(m, d, renderer, rows, t, pic, draw, x, color, title):
    r = rows[min(round(t * 50) - 1, len(rows) - 1)]
    d.qpos[:] = r["q"]
    mj.mj_fwdPosition(m, d)
    renderer.update_scene(d, camera=scene_camera(r))
    pic.paste(Image.fromarray(renderer.render()), (x, 208))
    draw.text((x, 172), title, font=font(27, 0), fill=color, anchor="lm")
    for j, key in enumerate(["fixed", "moving"]):
        a = x + 451 + j * 155
        col = color if r[key] else DIM
        draw.ellipse((a, 163, a + 18, 181), fill=col if r[key] else RULE)
        draw.text(
            (a + 29, 172),
            key.capitalize() + " jaw",
            font=font(20),
            fill=col,
            anchor="lm",
        )
    delta = r["tab"][0] - rows[0]["tab"][0]
    bend = sum(r["deg"])
    shift = r["rice"][0] - rows[0]["rice"][0]
    for i, (label, value) in enumerate(
        [
            ("FILLING   /   X", f"{shift:+.1f} mm"),
            ("TAB   /   X", f"{delta:+.1f} mm" if abs(delta) > 0.05 else "0.0 mm"),
            ("MAT BEND", f"{bend:.1f}°"),
        ]
    ):
        left = x + 258 * i
        draw.text((left, 692), label, font=font(17, 0), fill=DIM, anchor="lm")
        draw.text(
            (left, 736),
            value,
            font=font(34, 2),
            fill=INK if i < 2 else color,
            anchor="lm",
        )


def make():
    base = ROOT / "artifacts"
    runs = [base / "maki1", base / "miss"]
    assert [verify(path)["passed"] for path in runs] == [True, False]
    traces = [read(path / "trace.jsonl") for path in runs]
    for rows in traces:
        assert all(abs(r["t"] - (i + 1) * 0.02) < 0.0001 for i, r in enumerate(rows))
    m, d = build(filling_dx=0.03)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(base / "comparison.mp4"),
    ]
    with (
        mj.Renderer(m, 442, 760) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
    ):
        # Skip only the cross-board reposition. Both panels share the same time.
        ticks = np.r_[np.arange(0.04, 4.32, 0.04), np.arange(7.68, 21.96, 0.04)]
        for t in ticks:
            pic = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(pic)
            draw.text(
                (32, 69),
                "Can one arm fold a sushi mat?",
                font=font(44, 0),
                fill=INK,
                anchor="lm",
            )
            draw.text(
                (1564, 52),
                "SO-101    /    RUA + MuJoCo",
                font=font(23),
                fill=SEA,
                anchor="rm",
            )
            draw.text(
                (1564, 90),
                f"Paired replays    ·    {t:04.1f} s",
                font=font(21, 5),
                fill=DIM,
                anchor="rm",
            )
            draw.line((32, 125, 1568, 125), fill=RULE, width=2)
            panel(m, d, renderer, traces[0], t, pic, draw, 28, SEA, "Aligned")
            panel(m, d, renderer, traces[1], t, pic, draw, 812, RED, "6 mm off target")
            draw.line((32, 788, 1568, 788), fill=RULE, width=2)
            if t < 4.32:
                note = (
                    "In each run the same arm rolls a rigid filling toward the crease."
                )
            elif t < 10.5:
                note = "Watch the red tab. The moving jaw on the right misses it."
            elif t < 17.8:
                note = "Two passive hinges bend only where the arm has secured the tab."
            else:
                note = "Both runs completed 22 commands. Only the aligned grasp left the mat folded."
            draw.text((32, 842), note, font=font(28), fill=INK, anchor="lm")
            draw.line((32, 888, 32 + int((t / 22) * 1536), 888), fill=GOLD, width=4)
            if abs(t - 13.8) < 0.021:
                pic.save(base / "comparison.jpg", quality=95)
            encoder.stdin.write(pic.tobytes())
        for _ in range(2 * FPS):
            encoder.stdin.write(pic.tobytes())
        encoder.stdin.close()
        if encoder.wait(timeout=20):
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    make()
