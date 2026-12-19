"""A local display reconstructed from measured joint samples, contact and exact camera inputs.
Reading this log never blocks the control or rendering threads. No HTTP listener.
"""

import argparse
import json
import os
import subprocess
import tempfile
import time
from contextlib import chdir
from functools import lru_cache
from pathlib import Path

import numpy as np
from optics import PALETTE, SIDES, page
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
INK = "#172942"
MUTED = "#54657b"
FPS = 15
SPEED = 3
CANVAS = (1280, 720)


@lru_cache(None)
def font(size, weight):
    return ImageFont.truetype(
        "/System/Library/Fonts/Avenir Next.ttc",
        size,
        index={"bold": 0, "medium": 5, "semi": 2}[weight],
    )


def label(d, x, y, txt, size=18, fill=INK, weight="medium", anchor="la"):
    d.text((x, y), txt, font=font(size, weight), fill=fill, anchor=anchor)


def plot(d, segments):
    def xy(p):
        x, y = page(p)
        return (975 + 2.41 * x, 287 - 2.41 * y)

    for side, a, b in segments:
        x, y = xy(b)
        d.line([xy(a), xy(b)], fill=PALETTE[side], width=8)
        d.ellipse((x - 3.5, y - 3.5, x + 3.5, y + 3.5), fill=PALETTE[side])


class Stage:
    def __init__(self, out, live):
        self.out = out
        self.live = live
        os.environ["DRAW_OUTPUT"] = str(out)
        os.environ.pop("DRAW_PICKUP", None)
        # Importing duet_scene first puts the pinned fixture on sys.path.
        from duet_scene import DuetInk, make_scene  # isort: skip
        from arm_config import ArmConfig
        from mujoco_runtime import mujoco
        from scene import overview_camera

        self.mj = mujoco
        configs = {
            s: ArmConfig.model_validate(c)
            for s, c in json.loads((out / "scene.json").read_text()).items()
        }
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, chdir(tmp):
            self.m, self.data, _ = make_scene(configs)
        self.cam = overview_camera(configs)
        self.cam.lookat[:] = [0.165, 0, 0.094]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.745, -8, -48
        self.renderer = mujoco.Renderer(self.m, 480, 640, max_geom=12000)
        self.pens = DuetInk(self.m, None)
        self.mm = {s: 0.0 for s in SIDES}
        self.row = None
        self.turn = 1
        self.seen_red = False
        self.frame_cache = {}

    def push(self, row):
        for side in SIDES:
            if row[side]["down"] and self.row and self.row[side]["down"]:
                self.mm[side] += 1000 * float(
                    np.linalg.norm(
                        np.subtract(row[side]["tip"][:2], self.row[side]["tip"][:2])
                    )
                )
        self.pens.accumulate(row)
        self.row = row
        if row["q"][6] < 0.16:
            self.turn = 2
            self.seen_red = True
        if self.seen_red and row["q"][0] > -0.16:
            self.turn = 3

    def draw(self, finished=False):
        row = self.row
        self.data.qpos[:] = row["q"]
        self.mj.mj_forward(self.m, self.data)
        self.renderer.update_scene(self.data, camera=self.cam)
        self.pens.paint(self.renderer.scene)
        shot = Image.fromarray(self.renderer.render())
        im = Image.new("RGB", CANVAS, "#f0f3f7")
        d = ImageDraw.Draw(im)
        label(d, 32, 11, "Duet", 46, INK, "bold")
        label(d, 168, 32, "Two arms, one page", 23, MUTED, "medium")
        mode = "LIVE" if self.live else f"{SPEED}× REPLAY"
        label(
            d,
            1248,
            30,
            f"RUA  /  MuJoCo      {mode}      {row['t']:05.1f} s",
            19,
            INK,
            "semi",
            "ra",
        )
        d.line((32, 85, 1248, 85), fill="#c9d3dd", width=2)
        label(d, 32, 99, "SIMULATED SO-101 ARMS", 16, MUTED, "bold")
        label(d, 672, 99, "Measured joint poses", 16, MUTED, "medium", "ra")
        label(d, 698, 99, "CONTACT INK", 16, MUTED, "bold")
        contact = next((s for s in SIDES if row[s]["down"]), None)
        status = (contact.title() + " pen down") if contact else "Pens lifted"
        label(d, 1248, 98, status, 17, PALETTE.get(contact, MUTED), "semi", "ra")
        im.paste(shot, (32, 132))
        d.rectangle((698, 132, 1248, 444), fill="#fffefa")
        plot(d, self.pens.segments)
        for s, x in zip(SIDES, [32, 362]):
            d.ellipse((x, 646, x + 16, 662), fill=PALETTE[s])
            label(d, x + 26, 636, s.title(), 23, INK, "semi")
            label(d, x + 100, 636, f"{self.mm[s]:.0f} mm", 23, PALETTE[s], "semi")
        side = "right" if self.turn == 2 else "left"
        fname = (
            "03-left_page.jpg" if finished else f"{self.turn - 1:02}-{side}_page.jpg"
        )
        if fname not in self.frame_cache:
            with Image.open(self.out / fname) as snap:
                self.frame_cache[fname] = snap.resize(
                    (272, 204), Image.Resampling.LANCZOS
                )
        im.paste(self.frame_cache[fname], (698, 474))
        text = [
            (
                "Left camera",
                "Start a wing",
                "Blue sees a blank page",
                "and draws the first wing.",
            ),
            (
                "Right camera",
                "Mirror the ink",
                "Coral traces the blue wing",
                "and adds a spot of its own.",
            ),
            (
                "Left camera",
                "Match the spot",
                "Blue finds the coral spot",
                "and finishes the butterfly.",
            ),
            (
                "Final left view",
                "Both arms parked",
                "Each artist saw only",
                "its own page camera.",
            ),
        ][3 if finished else self.turn - 1]
        label(d, 994, 483, text[0].upper(), 17, PALETTE[side], "bold")
        label(d, 994, 520, text[1], 26, INK, "bold")
        for i, part in enumerate(text[2:]):
            label(d, 994, 564 + i * 27, part, 18, INK, "medium")
        label(
            d,
            994,
            643,
            "FINAL FRAME" if finished else f"INPUT    /    TURN  {self.turn}  OF  3",
            15,
            MUTED,
            "bold",
        )
        return im

    def follow(self):
        with (self.out / "trace.jsonl").open() as inp:
            for _ in range(1700):
                batch = inp.readlines()
                for line in batch:
                    self.push(json.loads(line))
                finished = (self.out / "parked.json").exists()
                if self.row and (batch or finished):
                    img = self.draw(finished)
                    tmp = self.out / "update.jpg"
                    img.save(tmp, quality=93)
                    tmp.replace(self.out / "live.jpg")
                if finished:
                    return
                time.sleep(0.13)
        raise TimeoutError("No final parked status")

    def movie(self):
        rows = [
            json.loads(line)
            for line in (self.out / "trace.jsonl").read_text().splitlines()
        ]
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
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
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            str(self.out / "duet.mp4"),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            i = 0
            saved = set()
            last_motion = max(
                r["t"]
                for r in rows
                if abs(r["q"][0] + 0.18) > 0.01 or abs(r["q"][6] - 0.18) > 0.01
            )
            for t in np.arange(
                0.02, min(rows[-1]["t"], last_motion + 0.5) + SPEED / FPS, SPEED / FPS
            ):
                while i < len(rows) and rows[i]["t"] <= t:
                    self.push(rows[i])
                    i += 1
                frame = self.draw()
                if (
                    self.turn not in saved
                    and self.row["left" if self.turn != 2 else "right"]["down"]
                ):
                    frame.save(self.out / f"preview-{self.turn}.jpg", quality=95)
                    saved.add(self.turn)
                encoder.stdin.write(frame.tobytes())
            final = self.draw(True)
            final.save(self.out / "preview.jpg", quality=95)
            for _ in range(3 * FPS):
                encoder.stdin.write(final.tobytes())
            encoder.stdin.close()
            if encoder.wait(timeout=20):
                raise RuntimeError("Movie encoding failed")
        print(self.out / "duet.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    out = args.run.resolve()
    if out.parent != ROOT / "artifacts":
        parser.error("Use a Duet artifact directory")
    stage = Stage(out, args.live)
    try:
        if args.live:
            stage.follow()
        else:
            stage.movie()
    finally:
        stage.renderer.close()
