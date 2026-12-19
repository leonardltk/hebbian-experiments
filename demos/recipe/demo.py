"""Rebuild both recipe experiments with deterministic local MuJoCo rollouts."""

import argparse
import json
import time
from pathlib import Path

import author
import isolate
from bench import PIN, mj, np
from kitchen import BINS, kitchen
from pen import Pen, pen_model
from solve_note import ink_picture, save, solve

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "cases.json").read_text())


def measured_error(source, copy):
    # Symmetric nearest point error between measured contact samples, in mm.
    a, b = (np.concatenate(p.ink) for p in (source, copy))

    def dist(x, y):
        # Bound memory without adding a scientific computing dependency.
        return np.concatenate(
            [
                np.sqrt((((u[:, None, :] - y) ** 2).sum(axis=2)).min(axis=1))
                for u in np.array_split(x, max(1, len(x) // 120))
            ]
        )

    coverage, precision = dist(a, b), dist(b, a)
    return {
        "source_intervals": len(source.ink),
        "copy_intervals": len(copy.ink),
        "source_contact_samples": len(a),
        "copy_contact_samples": len(b),
        "mean_mm": round(float((coverage.mean() + precision.mean()) / 2), 3),
        "p95_mm": round(float(np.percentile(np.r_[coverage, precision], 95)), 3),
        "source_within_1mm_pct": round(float((coverage <= 1).mean() * 100), 2),
        "copy_within_1mm_pct": round(float((precision <= 1).mean() * 100), 2),
        "pass": bool(
            min((coverage <= 1).mean(), (precision <= 1).mean()) >= 0.90
            and len(source.ink) == len(copy.ink)
        ),
    }


def reveal(case, output, pm, km):
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    source = Pen(pm, author.write(case["words"], case["writing_seed"]))
    motion = isolate.encode(source.sense(case["sensor_seed"]))
    words, copy, cook, execution = solve(
        motion, output, pm, km, expected_worker=CASES["worker_sha256"]
    )
    # Unseal original only for scoring and post-run inspection.
    original = case["words"]
    correct = sum(a == b for a, b in zip("".join(words), "".join(original)))
    text = {
        "exact": words == original,
        "reference": original,
        "decoded": words,
        "characters_correct": correct,
        "characters_total": len("".join(original)),
        "words_correct": sum(a == b for a, b in zip(words, original)),
        "words_total": len(original),
    }
    reproduction = measured_error(source, copy)
    summary = {
        "text": text,
        "reproduction": reproduction,
        "execution": execution,
        "end_to_end": text["exact"]
        and reproduction["pass"]
        and execution["pass"]
        and execution["observed_bottom_up"] == original,
        "identity": {
            "model": "so101_soft_gripper_camera",
            "pin": PIN,
            "mujoco": mj.__version__,
            "control": "local MuJoCo actuators",
            "timestep_s": pm.opt.timestep,
        },
        "sim_seconds": {
            "author": round(source.d.time, 2),
            "copy": round(copy.d.time, 2),
            "stack": round(cook.d.time, 2),
        },
        "samples_xyz": len(source.path),
        "prop_qpos_order": list(BINS),
    }
    save(output / "source.json", source.trace)
    save(output / "source-ink.json", source.ink)
    ink_picture(source.ink, "#163445").save(output / "source.png")
    save(output / "result.json", summary, True)
    print(
        "Contact error",
        reproduction["mean_mm"],
        "mm. Simulated stack",
        execution["observed_bottom_up"],
        "PASS" if summary["end_to_end"] else "FAIL",
        f"({time.perf_counter() - started:.2f} wall seconds)",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Fresh child directory in this project"
    )
    parser.add_argument("--case", choices=["demo", "holdout", "both"], default="both")
    args = parser.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(HERE):
        parser.error("Choose an output directory within the recipe project")
    root.mkdir(parents=True, exist_ok=False)
    pm, km = pen_model(), kitchen()
    results = {}
    for key in ["demo", "holdout"] if args.case == "both" else [args.case]:
        results[key] = reveal(CASES[key], root / key, pm, km)
    if not all(res["end_to_end"] for res in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
