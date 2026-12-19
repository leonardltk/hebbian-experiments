"""Single SO-101 plant, adapted from RUA examples/mujoco_sim/run.py (Apache 2.0)."""

import json
import sys
from pathlib import Path

# Import the fixture path before resolving RUA example modules.
from kitchen import build, program, scene, mj  # isort: skip
from arm_config import load_server_arms
from sim_plant import PlantArm, serve_plants

from measure import sample


def main(work, out, miss_mm):
    configs = load_server_arms(work)
    if list(configs) != ["arm"] or configs["arm"].sim_plant is None:
        raise RuntimeError("Simulator only")
    m, d = build(configs, filling_dx=0.030)
    plan = list(program(m, miss_mm))
    d.qpos[-6:-1] = d.ctrl[:5] = plan[0][2]
    mj.mj_forward(m, d)
    (out / "path.json").write_text(
        json.dumps([(name, q.tolist(), g) for name, _, q, g in plan])
    )
    a = configs["arm"]
    names = ["arm_" + j for j in a.server.joint_names]
    arm = PlantArm(
        joint_names=names,
        controller_joint_names=a.driven_joints,
        actuator_names=names,
        gripper_joint="arm_gripper",
        gripper_actuator="arm_gripper",
        effort_per_newton_metre=a.simulation_model.effort_per_newton_metre(2.94),
        reported_load_percent_per_radian_of_lead=a.reported_load_percent_per_radian_of_lead,
        command_delay_seconds=scene.command_delay_seconds(m, "arm"),
        step_timeout_seconds=a.sim_plant.reply_timeout_seconds,
    )
    with (out / "trace.jsonl").open("x", buffering=1) as f:

        def record():
            f.write(json.dumps(sample(m, d)) + "\n")
            if d.time > 180:
                raise TimeoutError("Exceeded simulation limit")

        serve_plants(m, d, {"arm": arm}, work, after_step=record)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
