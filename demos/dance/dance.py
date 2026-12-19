"""Retarget a moving marker clip to one simulated SO-101."""

import argparse
import hashlib
import json
import signal
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

from movement import plan
from preview import render
from run_sim import HERE, dump, simulate
from score import score
from video import MARKER, frames, synthesize, track


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "clip",
        type=Path,
        nargs="?",
        help="Local movie. Omit to generate a moving comet.",
    )
    ap.add_argument("--color", default=MARKER, help="6-digit RGB hex for the marker")
    ap.add_argument(
        "--name",
        default=datetime.now().strftime("run-%Y%m%d-%H%M%S"),
        help="New folder name inside artifacts/",
    )
    ap.add_argument(
        "--plan-only",
        action="store_true",
        help="Decode and plan offline without starting RUA",
    )
    ap.add_argument(
        "--baseline",
        action="store_true",
        help="Use sparse samples without feed-forward compensation",
    )
    ap.add_argument(
        "--no-video",
        action="store_true",
        help="Measure and save evidence without rendering the MP4",
    )
    ap.add_argument(
        "--replay",
        metavar="RUN",
        help="Render a previous --no-video run, without launching the simulator",
    )
    ap.add_argument(
        "--silent",
        action="store_true",
        help="Omit synthesized music on the generated demo",
    )
    args = ap.parse_args()
    if args.replay:
        if args.no_video or args.plan_only or args.baseline:
            ap.error(
                "--replay takes only the original clip, if needed, and optionally --silent"
            )
        args.name = args.replay
    if Path(args.name).name != args.name or not args.name or args.name.startswith("."):
        ap.error("--name must be a single new folder name")
    output = HERE / "artifacts" / args.name
    if not output.resolve().is_relative_to(HERE):
        ap.error("Invalid output path.")
    if args.replay:
        metadata = json.loads((output / "source.json").read_text())
        path = output / "comet.mp4" if metadata["generated"] else args.clip
        if not path:
            ap.error("Pass the original local clip for this run.")
        if (output / "preview.mp4").exists():
            ap.error("Replay already exists.")
        raw = frames(path)
        if hashlib.sha256(raw).hexdigest() != metadata["decoded_sha256"]:
            ap.error("Source pixels differ from the measured run.")
        render(output, raw, music=metadata["generated"] and not args.silent)
        return
    output.mkdir(parents=True, exist_ok=False)
    print(output, flush=True)
    path = args.clip
    if path is None:
        path = output / "comet.mp4"
        synthesize(path)
    raw = frames(path)
    dump(
        output / "source.json",
        {
            "generated": args.clip is None,
            "marker": args.color,
            "decoded_sha256": hashlib.sha256(raw).hexdigest(),
            "baseline": args.baseline,
        },
    )
    xy, good, smooth = track(raw, args.color)
    t, yz, knots, q = plan(smooth, compensate=not args.baseline)
    print(f"Tracked {good.sum()}/{len(raw)} frames.", flush=True)
    np.savetxt(
        output / "track.csv",
        np.c_[t, xy, good, yz],
        delimiter=",",
        header="time_s,x_px,y_px,detected,target_y_m,target_z_m",
        comments="",
        fmt="%.8f",
    )
    np.savetxt(
        output / "poses.csv",
        np.c_[knots, q],
        delimiter=",",
        header="time_s,pan,lift,elbow,flex,roll",
        comments="",
        fmt="%.8f",
    )
    if not args.plan_only:
        simulate(output, knots, q)
        score(output)
        if not args.no_video:
            render(output, raw, music=args.clip is None and not args.silent)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Dance stopped. {error}") from error
