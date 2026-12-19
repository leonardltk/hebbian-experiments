"""Render measured MuJoCo states in a live window or into a local MP4 replay."""

import argparse
import json
import math
import signal
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import kitchen_scene as scene  # isort: skip
from arm_config import ArmConfig
from mujoco_runtime import mujoco as mj

from orders import MENU, ROOT
from recipe import FOOD_R, PLATE, PLATE_R

FPS = 20
SPEED = 1.6
OUT = ROOT / "artifacts"
DARK = "#112e30"
INK = "#143939"
MUTE = "#546c68"
TEAL = "#006f62"
PAPER = "#fcf9ef"
FRUITS = ["#e04635", "#509954", "#f38928"]
FONT = "/System/Library/Fonts/Avenir Next.ttc"
RAW = [
    "-f",
    "rawvideo",
    "-pixel_format",
    "rgb24",
    "-video_size",
    "1280x720",
    "-framerate",
    str(FPS),
    "-i",
    "pipe:0",
]


@lru_cache(maxsize=32)
def face(px, index=5):
    return ImageFont.truetype(FONT, px, index=index)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def wrap(text, width, font):
    result = []
    for word in text.split():
        if not result or font.getlength(result[-1] + " " + word) > width:
            result.append(word)
        else:
            result[-1] += " " + word
    return result


class Counter:
    def __init__(self, out):
        self.order = read(out / "order.json")
        configs = {
            "arm": ArmConfig.model_validate_json((out / "fixture.json").read_text())
        }
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            self.model, self.data, _ = scene.build(configs, Path(tmp))
        self.cam = scene.view(configs)
        self.renderer = mj.Renderer(self.model, 720, 780)
        self.initial = None

    def frame(self, row, badge, *, final=None, waiting=False):
        # No extrapolation, reverse kinematics or physics stepping here.
        if self.initial is None:
            self.initial = row
        self.data.qpos[:] = row["q"]
        mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam)
        result = Image.new("RGB", (1280, 720), PAPER)
        result.paste(Image.fromarray(self.renderer.render()), (0, 0))
        draw = ImageDraw.Draw(result)

        def text(x, y, s, px=20, weight=5, c=INK, anchor="lt"):
            draw.text((x, y), s, font=face(px, weight), fill=c, anchor=anchor)

        def rule(y):
            draw.line((820, y, 1240, y), fill="#cbd6cc", width=2)

        def dot(x, y, r, c):
            draw.ellipse((x - r, y - r, x + r, y + r), fill=c)

        # The left side is a camera reconstructed from the measured positions.
        draw.rounded_rectangle((568, 24, 753, 92), radius=12, fill="#0e2229")
        text(660, 37, "SO-101   /   MuJoCo", 16, 2, "#b0d5cd", "mt")
        text(660, 62, f"{row['t']:.2f} s", 21, 0, "white", "mt")
        text(28, 673, badge, 20, 2, "#cfebe3")
        text(820, 44, "Salad service", 38, 0)
        for i, c in enumerate(FRUITS):
            dot(1177 + i * 25, 61, 10, c)
        rule(109)
        source = "SYNTHETIC SPEECH" if self.order["source"] == "wav" else "TYPED ORDER"
        text(820, 139, source, 16, 0, TEAL)
        transcript = self.order["transcript"].capitalize() or "Unclear audio"
        for px in [34, 30, 26, 22]:
            quote = wrap("“" + transcript + "”", 419, face(px, 2))
            if len(quote) <= 3:
                break
        for i, line in enumerate(quote[:3]):
            text(818, 174 + i * (px + 6), line, px, 2)
        text(820, 311, "INGREDIENT", 15, 0, MUTE)
        text(1240, 311, "DISPLACEMENT", 15, 0, MUTE, "rt")
        rule(340)
        count = 0
        for i, k in enumerate(MENU):
            y = 369 + 69 * i
            distance = math.dist(row["xyz"][k][:2], self.initial["xyz"][k][:2]) * 1000
            plated = (
                k in row["supported"]
                and math.dist(row["xyz"][k][:2], PLATE) + FOOD_R <= PLATE_R
            )
            requested = k in self.order["items"]
            if plated:
                count += 1
            state = (
                "Pushing"
                if k in row["hits"]
                else "On plate"
                if plated
                else "Ordered"
                if requested
                else "Excluded"
                if k in self.order["excluded"]
                else "On hold"
                if self.order["clarify"]
                else "Skipped"
            )
            dot(831, y + 7, 10, FRUITS[i])
            text(855, y - 2, k.title(), 22, 2)
            text(995, y + 1, state, 17, 2, TEAL if requested else MUTE)
            text(1240, y - 1, f"{distance:.1f} mm", 21, 2, INK, "rt")
            rule(y + 40)

        if final is not None and not final["ok"]:
            title, note = "Check failed", "Inspect the run evidence."
        elif self.order["clarify"]:
            title, note = "Clarify before moving", self.order["clarify"]
        elif final is not None:
            title, note = (
                "Order complete",
                f"{count} plated. All movement checks passed.",
            )
        elif waiting:
            title, note = "Order received", "Arm disabled during order review."
        elif row["hits"]:
            title, note = "Paddle contact", "Moving " + row["hits"][0] + "."
        else:
            title, note = (
                "Plating",
                f"{count} of {len(self.order['items'])} on the plate.",
            )
        color = "#7b4112" if self.order["clarify"] else DARK
        draw.rounded_rectangle((813, 569, 1247, 694), radius=18, fill=color)
        text(835, 590, title, 25, 0, "white")
        for i, line in enumerate(wrap(note, 390, face(18))[:2]):
            text(
                835,
                628 + 23 * i,
                line,
                18,
                5,
                "#fff4d4" if self.order["clarify"] else "#c6eee1",
            )
        return result


@contextmanager
def screen(out):
    counter = Counter(out)
    try:
        yield counter
    finally:
        counter.renderer.close()


@contextmanager
def pipe(command):
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        yield proc.stdin
    finally:
        try:
            proc.stdin.close()
            code = proc.wait(timeout=12)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=4)
        if code:
            raise RuntimeError(f"{command[0]} exited with code {code}")


def encoder(path, audio=None):
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *RAW]
    if audio:
        args += ["-i", str(audio), "-c:a", "aac", "-b:a", "96k"]
    return [
        *args,
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]


def clip():
    parts, sound = [], bytearray()
    for stem in ("garden", "sunset", "choice"):
        folder = OUT / stem
        rows = lines(folder / "trace.jsonl")
        with wave.open(str(ROOT / "samples/orders" / (stem + ".wav"))) as audio:
            words = audio.readframes(audio.getnframes())
        lead = math.ceil((len(words) / 32000 + 0.6) * FPS)
        frames = math.ceil((rows[-1]["t"] - rows[0]["t"]) * FPS / SPEED)
        tail = 2 * FPS if stem != "choice" else 3 * FPS
        length = (lead + frames + tail) * 32000 // FPS
        sound.extend((bytes(8000) + words).ljust(length, b"\0"))
        parts.append((folder, rows, lead, frames, tail))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        wav = Path(tmp) / "orders.wav"
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(sound)
        with pipe(encoder(OUT / "salad.mp4", wav)) as output:
            for n, (folder, rows, lead, frames, tail) in enumerate(parts, 1):
                print("Rendering", folder.name, flush=True)
                badge = f"Order {n} of 3    /    RUA replay   ×{SPEED}"
                with screen(folder) as counter:
                    start = counter.frame(rows[0], badge, waiting=True).tobytes()
                    for _ in range(lead):
                        output.write(start)
                    j = 0
                    for i in range(frames):
                        target = rows[0]["t"] + i * SPEED / FPS
                        while j + 1 < len(rows) and rows[j + 1]["t"] <= target:
                            j += 1
                        frame = counter.frame(rows[j], badge)
                        if n == 1 and "tomato" in rows[j]["hits"] and i % 3 == 0:
                            frame.save(OUT / "contact.jpg", quality=94)
                        output.write(frame.tobytes())
                    end = counter.frame(
                        rows[-1], badge, final=read(folder / "result.json")
                    )
                    end.save(folder / "receipt.jpg", quality=94)
                    for _ in range(tail):
                        output.write(end.tobytes())


def read_latest(stream, old):
    # A write may still be in progress at the end of the file.
    for _ in range(5000):
        pos = stream.tell()
        data = stream.readline()
        if not data.endswith("\n"):
            stream.seek(pos)
            break
        old = json.loads(data)
    return old


def live(args):
    name = datetime.now().strftime("live-%Y%m%d-%H%M%S-%f")
    out = OUT / name
    source = ["--wav", str(args.wav.resolve())] if args.wav else ["--text", args.text]
    runner = subprocess.Popen(
        [
            sys.executable,
            "-B",
            ROOT / "plate.py",
            *source,
            "--name",
            name,
            "--wait-for-display",
        ],
        cwd=ROOT,
    )
    player = None
    try:
        for _ in range(400):
            if runner.poll() is not None:
                raise RuntimeError("Simulator exited before display startup")
            if (out / "events.jsonl").is_file() and (
                out / "trace.jsonl"
            ).stat().st_size:
                break
            time.sleep(0.05)
        else:
            raise TimeoutError("Simulator not ready")
        cmd = (
            encoder(out / "headless.mp4")
            if args.headless
            else [
                "ffplay",
                "-loglevel",
                "error",
                "-an",
                "-autoexit",
                "-window_title",
                "Salad service  /  SO-101 simulation",
                *RAW,
            ]
        )
        badge = "RUA   /   Live simulation"
        with (
            screen(out) as counter,
            pipe(cmd) as output,
            (out / "trace.jsonl").open() as trace,
        ):
            start = time.monotonic()
            delay = 1.2
            if args.wav:
                with wave.open(str(args.wav)) as w:
                    delay = w.getnframes() / w.getframerate() + 0.75
            row, sent = None, False
            for i in range(70 * FPS):
                row = read_latest(trace, row)
                if runner.poll() is not None:
                    if runner.returncode:
                        raise RuntimeError(f"Run failed, see {out}")
                    last = counter.frame(row, badge, final=read(out / "result.json"))
                    last.save(out / "receipt.jpg", quality=94)
                    for _ in range(3 * FPS):
                        output.write(last.tobytes())
                    break
                output.write(counter.frame(row, badge, waiting=not sent).tobytes())
                if i == 7 and not args.headless and args.wav:
                    player = subprocess.Popen(["afplay", str(args.wav.resolve())])
                if not sent and time.monotonic() - start >= delay and i >= 8:
                    if player is not None:
                        player.wait(timeout=12)
                        if player.returncode:
                            raise RuntimeError("Synthetic order playback failed")
                    (out / "display.ready").touch()
                    sent = True
                time.sleep(max(0, start + (i + 1) / FPS - time.monotonic()))
            else:
                raise TimeoutError("Viewer deadline exceeded")
    finally:
        for child in (player, runner):
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait(timeout=16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--clip", action="store_true", help="Render the three saved WAV runs"
    )
    mode.add_argument(
        "--wav", type=Path, help="Play a synthetic order and watch a fresh run"
    )
    mode.add_argument("--text", help="Type an order and watch a fresh run")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Encode the live display silently instead of opening a window",
    )
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGALRM, signal.default_int_handler)
    signal.alarm(180 if args.clip else 90)
    if args.clip:
        clip()
    else:
        live(args)


if __name__ == "__main__":
    main()
