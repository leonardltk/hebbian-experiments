"""Review completed native jobs against measured plant telemetry, with no server."""

import argparse
import json
from pathlib import Path

from kitchen import ROOT
from measure import read, score


def verify(folder: Path):
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["mode"] != "native":
        raise ValueError("Expected a native RUA run")
    planned = json.loads((folder / "path.json").read_text())[1:]
    commands = read(folder / "commands.jsonl")
    end = json.loads((folder / "final.json").read_text())
    if (
        len(commands) != 22
        or end["completed"] != len(commands)
        or len(planned) != len(commands)
    ):
        raise ValueError("Missing RUA jobs")
    for (name, q, g), job in zip(planned, commands, strict=True):
        if (
            job["robot"] != "so101-mujoco"
            or job["phase"] != name
            or job["status"]["state"] != "completed"
        ):
            raise ValueError(f"Incomplete or wrong job at {name}")
        action = job["cmd"]
        if action["kind"] == "move":
            if q != action["goal"]["joints"]:
                raise ValueError(f"Wrong target at {name}")
        elif (
            action["kind"] != "gripper"
            or abs(g / 1.5 - action["gripper_opening"]) > 1e-6
        ):
            raise ValueError(f"Wrong grip at {name}")
    if end["mode"] != "holding" or end["fault"] or end["interlocks"] or end["record"]:
        raise ValueError("Final controller state did not pass")
    measured = score(read(folder / "trace.jsonl"))
    saved = json.loads((folder / "summary.json").read_text())
    if saved != measured:
        raise ValueError("Recomputed outcomes disagree with saved summary")
    return measured


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument(
        "--expect-failure", action="store_true", help="verify a negative control"
    )
    args = parser.parse_args()
    for name in args.names:
        stats = verify(ROOT / "artifacts" / name)
        failures = [key for key, value in stats["tests"].items() if not value]
        print(
            name, "22 jobs verified", "PASS" if stats["passed"] else "FAIL", *failures
        )
        if args.expect_failure == stats["passed"]:
            raise SystemExit("Unexpected trial verdict")
