"""Privileged simulator guard and inverse kinematics. No drawing decisions here."""

import asyncio
import itertools
import json
import os
import subprocess
import sys
from contextlib import chdir
from pathlib import Path

import numpy as np
from hebbian_rua.client.contract.server_api import (
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
)
from optics import SIDES, world

CLEAR = 0.039
PRESS = 0.0113


class Solver:
    """Use the mounted nib's Jacobian in a separate planning model, never the running plant."""

    def __init__(self, tmp, out):
        os.environ["DRAW_OUTPUT"] = str(out)
        os.environ.pop("DRAW_PICKUP", None)
        # Importing duet_scene first puts the pinned fixture on sys.path.
        from duet_scene import home, make_scene  # isort: skip
        from arm_config import ArmConfig
        from mujoco_runtime import mujoco

        self.mj = mujoco
        self.config = {
            s: ArmConfig.model_validate(c)
            for s, c in json.loads((out / "scene.json").read_text()).items()
        }
        cache = tmp / "plan"
        cache.mkdir()
        with chdir(cache):
            self.m, self.d, _ = make_scene(self.config)
        self.home = home

    def ik(self, side, uv, z):
        u, v = uv
        if not (-105 <= u <= 105 and -76 <= v <= 76 and z in (CLEAR, PRESS)):
            raise ValueError("Out of page workspace")
        m, d = self.m, self.d
        c = self.config[side]
        goal = world(u, v, z)
        nib = m.geom(side + "_nib").id
        joints = [m.joint(side + "_" + name) for name in c.server.joint_names]
        pos = [x.qposadr[0] for x in joints]
        dof = [x.dofadr[0] for x in joints[:4]]
        q = np.array([0.68 if side == "left" else -0.68, -0.6, 0.67, 1.48, 0.0])
        jac = np.zeros((3, m.nv))
        compensated = False
        for _ in range(20):
            d.qpos[pos] = q
            self.mj.mj_forward(m, d)
            delta = goal - d.geom(nib).xpos
            if np.linalg.norm(delta) < 1e-6:
                if z == PRESS and not compensated:
                    # Deflection under a normal load is proportional to J K^-1 Jᵀ.
                    # Compensate only XY for ~2.4 mm of vertical servo yield measured in pen03.
                    self.mj.mj_jacGeom(m, d, jac, None, nib)
                    j = jac[:, dof]
                    stiffness = np.array(
                        [
                            m.actuator(side + "_" + n).gainprm[0]
                            for n in c.server.joint_names[:4]
                        ]
                    )
                    response = j @ (j[2] / stiffness)
                    goal[:2] -= 0.0024 * response[:2] / response[2]
                    compensated = True
                    continue
                if np.any(q < c.lower_limits) or np.any(q > c.upper_limits):
                    raise ValueError(f"Outside joint range {q}")
                return q.tolist()
            self.mj.mj_jacGeom(m, d, jac, None, nib)
            q[:4] += np.linalg.pinv(jac[:, dof]) @ delta
        raise ValueError("IK did not converge")

    def steps(self, side, strokes):
        def move(q, speed=0.8):
            return JobMove(
                goal=JobJointsGoal(joints=q),
                max_joint_speed=speed,
                max_joint_acceleration=1.4 if speed < 0.25 else None,
            )

        steps = []
        for stroke in strokes:
            steps.append(move(self.ik(side, stroke[0], CLEAR), 1.15))
            points = [stroke[0]]
            for a, b in itertools.pairwise(stroke):
                if np.linalg.norm(np.subtract(a, b)) > 25:
                    points.append(np.mean([a, b], axis=0))
                points.append(b)
            line = [self.ik(side, p, PRESS) for p in points]
            steps.append(move(line[0], 0.2))
            steps.extend(move(target, 0.19) for target in line[1:])
            steps.append(move(self.ik(side, stroke[-1], CLEAR), 0.44))
        steps.append(move(self.home(side), 1.15))
        return steps


async def perform(server, tmp, out, photos, args, check, capture):
    plan = Solver(tmp, out)
    for side in SIDES:
        state = await check()
        a = next(a for a in state.arms if a.arm == side)
        if (
            a.mode.value != "disabled"
            or not (
                await server.arm(side).enable(expected_revision=a.revision)
            ).completed
        ):
            raise RuntimeError(f"{side} could not enable")
    for turn, side in enumerate(
        ("left", "right") if args.probe else ("left", "right", "left"), 1
    ):
        if args.probe:
            sign = -1 if side == "left" else 1
            decision = {
                "strokes": [
                    [
                        [x * sign, y]
                        for x, y in [
                            (1, 14),
                            (21, 32),
                            (45, 47),
                            (67, 52),
                            (82, 42),
                            (80, 26),
                            (68, 10),
                            (47, -2),
                        ]
                    ]
                ]
            }
        else:
            # Launch with an empty working directory. The private camera is the only runtime observation.
            sandbox = tmp / f"artist-{turn}"
            sandbox.mkdir()
            style = args.left if side == "left" else args.right
            payload = photos[side + "_page"]
            result = await asyncio.to_thread(
                subprocess.run,
                [
                    sys.executable,
                    "-B",
                    Path(__file__).with_name("policies.py"),
                    side,
                    style,
                ],
                cwd=sandbox,
                check=False,
                input=payload,
                env={"PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                timeout=8,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.decode()[:1000])
            decision = json.loads(result.stdout)
            decision.update(frame=f"{turn - 1:02}-{side}_page.jpg", style=style)
            print(decision["intent"], decision["features"], flush=True)
        (out / f"{turn:02}-{side}.json").write_text(json.dumps(decision, indent=2))
        if (
            not decision["strokes"]
            or len(decision["strokes"]) > 4
            or sum(map(len, decision["strokes"])) > 55
        ):
            raise RuntimeError("Insufficient visual evidence, holding")
        steps = plan.steps(side, decision["strokes"])
        state = await check()
        arm = next(a for a in state.arms if a.arm == side)
        if any(
            a.mode.value != "holding"
            or np.max(np.abs(np.asarray(a.measured_joints) - plan.home(a.arm))) > 0.03
            for a in state.arms
        ):
            raise RuntimeError("Both arms must be parked before each turn")
        print(f"Turn {turn} {side} {len(steps)} moves", flush=True)
        result = await server.arm(side).run_job(
            steps,
            purpose=f"Draw from {side} page camera",
            expected_revision=arm.revision,
        )
        print(type(result.phase).__name__, flush=True)
        (out / f"{turn:02}-phase.json").write_text(
            result.phase.model_dump_json(indent=2)
        )
        if not isinstance(result.phase, JobRunCompleted):
            raise RuntimeError(str(result.phase)[:1200])  # noqa: TRY004 - failed RUA job
        state = await check()
        photos = await capture(server, out, f"{turn:02}")
        (out / f"{turn:02}-sheet.png").write_bytes((out / "sheet.png").read_bytes())
    for side in SIDES:
        state = await check()
        a = next(a for a in state.arms if a.arm == side)
        if (
            a.mode.value != "holding"
            or np.max(np.abs(np.asarray(a.measured_joints) - plan.home(side))) > 0.03
        ):
            raise RuntimeError("Did not return to park")
        if not (await server.arm(side).disable(expected_revision=a.revision)).completed:
            raise RuntimeError("Could not disable after park")
    final = await check()
    modes = {a.arm: a.mode.value for a in final.arms}
    if set(modes.values()) != {"disabled"}:
        raise RuntimeError("Simulated arm still enabled")
    (out / "parked.json").write_text(json.dumps(modes))
    print("All jobs complete, both arms parked and disabled", flush=True)
