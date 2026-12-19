"""Offline only. Check whether the saved page targets fit a single centered SO-101.
No RUA connection, plant integration, movement or collision certification.
"""

import json
import os
import sys
import tempfile
from contextlib import chdir
from pathlib import Path

import numpy as np
from conductor import Solver

ROOT = Path(__file__).resolve().parent.parent


class Centered(Solver):
    def __init__(self, run):
        os.environ["DRAW_OUTPUT"] = str(run)
        os.environ.pop("DRAW_PICKUP", None)
        from duet_scene import ds, home  # isort: skip
        from arm_config import ArmConfig
        from settings import MujocoSettings
        from so101_model import So101MujocoModelPin

        if not So101MujocoModelPin.load().model_path.is_file():
            raise ValueError("Need cached pinned model")
        config = ArmConfig.model_validate(
            json.loads((run / "scene.json").read_text())["left"]
        )
        config.base_pose = None
        self.config = {"left": config}
        self.mj = ds.mujoco
        self.home = home
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, chdir(tmp):
            self.m, self.d = ds.scene.build_scene(
                self.config, MujocoSettings(environment=ds.prepare())
            )


def feasibility(run):
    single = Centered(run)
    c = single.config["left"]
    goals = []
    for file in ("01-left.json", "02-right.json", "03-left.json"):
        strokes = json.loads((run / file).read_text())["strokes"]
        # Use the same one arm for every path. Exclude the bimanual parking target.
        goals.extend(step.goal.joints for step in single.steps("left", strokes)[:-1])
    q = np.array(goals)
    margin = np.minimum(q.min(axis=0) - c.lower_limits, c.upper_limits - q.max(axis=0))
    return {
        "test": "centered single SO-101, static joint limits only",
        "targets": len(q),
        "base_m": [0, 0, 0],
        "min_limit_margin_rad": round(float(margin.min()), 4),
        "executed": False,
        "collision_checked": False,
    }


if __name__ == "__main__":
    run = Path(sys.argv[1]).resolve()
    if run.parent != ROOT / "artifacts":
        raise SystemExit("Choose a saved Duet run")
    print(json.dumps(feasibility(run), indent=2))
