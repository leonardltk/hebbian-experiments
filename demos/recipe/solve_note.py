"""Solve a motion-only challenge. Does not import the author or reference cases."""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

import isolate
from kitchen import BINS, Cook, kitchen
from pen import Pen, pen_model


def save(path, data, pretty=False):
    if pretty:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        path.write_bytes(isolate.encode(data))


def ink_picture(strokes, color):
    im = Image.new("RGB", (860, 740), "#fbf8ef")
    dr = ImageDraw.Draw(im)
    for stroke in strokes:
        for x, y in stroke:
            x, y = 20 + 10 * x, 40 + 10 * y
            dr.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color)
    return im


def solve(motion, output, pm, km, expected_worker=None):
    # This call is the entire decoder interface. No labels, images, poses, ink,
    # filenames, environment variables or controller commands cross the pipe.
    if (
        expected_worker
        and isolate.digest(isolate.SOURCE.read_bytes()) != expected_worker
    ):
        raise RuntimeError("Worker changed since holdout was defined")
    read, receipt = isolate.run(motion)
    save(output / "receipt.json", receipt, True)
    save(output / "decoded.json", read, True)
    if "error" in read:
        raise ValueError(read["error"])
    (output / "motion.json").write_bytes(motion)
    words = read["words"]
    print("Read", *words, flush=True)
    if len(words) != 3 or len(set(words)) != 3 or not set(words) <= set(BINS):
        raise ValueError("Unknown ingredient, duplicate or incomplete order")
    copy = Pen(pm, read["strokes"])
    cook = Cook(km)
    execution = cook.execute(words)
    save(output / "copy.json", copy.trace)
    save(output / "copy-ink.json", copy.ink)
    ink_picture(copy.ink, "#006c68").save(output / "copy.png")
    save(output / "stack.json", cook.trace)
    return words, copy, cook, execution


def poster(output, cook, words):
    from render import (
        ACCENT,
        HEIGHT,
        MUTE,
        PAPER,
        WIDTH,
        H,
        W,
        chip,
        label,
        mj,
        txt,
        view,
    )

    im = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    dr = ImageDraw.Draw(im)
    chip(dr, 52, 25, "HEBBIAN   /   LIVE CHALLENGE")
    txt(dr, 1388, 44, "MUJOCO   /   SO-101", 20, "mono", ACCENT, "rm")
    txt(dr, 52, 88, "   /   ".join(words), 47, "bold")
    label(dr, 52, 178, "MEASURED COPY", ACCENT)
    label(dr, 710, 178, "FINAL STACK   /   VERIFIED", ACCENT)
    with Image.open(output / "copy.png") as ink:
        im.paste(ink.resize((604, 520), Image.Resampling.LANCZOS), (52, 221))
    with mj.Renderer(cook.m, height=H, width=W) as r:
        picture = view(cook.m, mj.MjData(cook.m), r, cook.trace[-1], "final")
        im.paste(picture.resize((686, 515), Image.Resampling.LANCZOS), (702, 221))
    txt(
        dr,
        52,
        769,
        "Input   /   XYZ only     •     Synthetic pen motion and simulated ingredient blocks",
        19,
        "mono",
        MUTE,
    )
    im.save(output / "preview.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--poster",
        action="store_true",
        help="Render a still using local macOS graphics",
    )
    args = parser.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(isolate.HERE):
        parser.error("Use a fresh directory inside this project")
    motion = sys.stdin.buffer.read(500001)
    if not 0 < len(motion) <= 500000:
        parser.error("Missing or oversized note")
    root.mkdir(parents=True, exist_ok=False)
    try:
        words, copy, cook, execution = solve(motion, root, pen_model(), kitchen())
    except ValueError as exc:
        raise SystemExit(f"Cannot execute this note. {exc}") from exc
    save(root / "execution.json", execution, True)
    print(
        len(copy.ink),
        "measured strokes. Simulated stack from bottom to top",
        " / ".join(execution["observed_bottom_up"]),
    )
    if not execution["pass"]:
        raise SystemExit("Placement failed")
    print("PASS. All three free blocks lifted, carried and supported in order.")
    if args.poster:
        poster(root, cook, words)
        print(root / "preview.jpg")


if __name__ == "__main__":
    main()
