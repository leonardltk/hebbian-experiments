"""Pan-only Arm Studio mode. The UI never accepts an endpoint or joint trajectory."""

import asyncio
import json
import os
import tempfile
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import flight

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROMPT = """You control a private SO-101 simulator. A purple cap between the base and teal cup holds two loose brown capsules. Interpret requests and follow-ups in the user's language.
Each run approaches the cap from rest or B, grasps one pill and carries it to A. After a miss use the other pill, refilling the cap after two misses. End on the first verified hit. Only base pan
advances from the minimum pan to the maximum at B. The reference cup is under the gripper halfway along the arc at zero pan.
Practice places the cup slightly outside the arc, adjusts reach during carry before A and jaw timing during pan, repeats the reference, reviews the camera and
encoders with GPT, and retries until the first verified hit or the attempt cap.
Use practice only when asked to train or randomize the cup, with trigger_pct zero.
Reset returns to rest and refills the cap with two pills. RUA runs at maximum
permitted settings. Gravity and contact determine
the outcome. Use simulate once for a requested sweep or reset. A request to drop the
pill in the cup means sweep. For an earlier or later release adjust the current
trigger percentage of pan travel, within the permitted range. Use the current
settings if no adjustment was requested. To change just the rate, give zero
for trigger_pct so the simulator selects the calibrated jaw timing for that rate.
A run begins with a fresh grasp even if the
last pill landed elsewhere. Reset returns to rest without a sweep. Explain unsupported
motions and clarify ambiguous goals. Answer questions using measured evidence.
Do not treat startup as a hit. Report only the new attempt's measured result when
available. A prior sweep is history. Never move hardware. Keep replies short."""
TOOL = dict(
    type="function",
    name="simulate",
    strict=True,
    description="Run one pan drop, reset to centered A, or start randomized camera practice. Use zero to retain current timing or control rate.",
    parameters=dict(
        type="object",
        additionalProperties=False,
        required=["ack", "action", "hz", "trigger_pct"],
        properties=dict(
            ack=dict(type="string", description="Brief acknowledgement."),
            action=dict(type="string", enum=["drop", "reset", "practice"]),
            hz=dict(type="integer", enum=[0, *flight.RATES]),
            trigger_pct=dict(
                type="number",
                description="Zero for current (calibrated if rate changes) or 20 to 65 percent of the sweep, in tenths of a percent.",
            ),
        ),
    ),
)


def validate(args, settings):
    if (
        not isinstance(args, dict)
        or set(args) != {"ack", "action", "hz", "trigger_pct"}
        or not isinstance(args["ack"], str)
        or type(args["hz"]) is not int
        or type(args["trigger_pct"]) not in (int, float)
    ):
        raise ValueError("Invalid sweep request")
    if args["action"] == "reset" and args["hz"] == args["trigger_pct"] == 0:
        return None
    if args["action"] == "practice" and args["trigger_pct"] == 0:
        return flight.select("drop", args["hz"] or settings["hz"])
    if args["action"] != "drop":
        raise ValueError("Use drop or reset")
    hz = args["hz"] or settings["hz"]
    current = settings["trigger_pct"] if hz == settings["hz"] else None
    return flight.select("drop", hz, args["trigger_pct"] or current)


def world(state):
    ready = state["sweep"]
    p = state.get("preview") or {}
    measured = p.get("trial")
    return dict(
        simulation_only=True,
        phase=state["phase"],
        active=state.get("trial"),
        settings=state["settings"],
        pan_A_deg=flight.PAN_A,
        pan_B_deg=flight.PAN_B,
        calibrated_trigger_by_hz=flight.DROP_TRIGGERS,
        cup=dict(
            radius_mm=ready["radius_mm"],
            height_mm=ready["height_mm"],
            layout="practice" if state.get("radial") else "center",
            camera_estimate=state.get("cameraFit"),
            reach_mm=state.get("reach", 0),
        ),
        practice_status=state.get("practiceStatus"),
        pill_location=(
            ("teal cup" if measured["hit"] else "see measured result")
            if measured
            else "in motion"
            if state.get("trial")
            else "two pills in the cap"
        ),
        displayed_joints_deg=p.get("degrees", state["degrees"]),
        last_result=measured.get("details") if measured else None,
        prior_run=(state.get("lastReplay") or {}).get("details"),
    )


@asynccontextmanager
async def ready():
    """Hold the validated, disabled MuJoCo start in a separate native process."""
    with tempfile.TemporaryDirectory(prefix="arm-sweep-", dir="/private/tmp") as tmp:
        p = await asyncio.create_subprocess_exec(
            ROOT / "rua/.venv/bin/python",
            "-B",
            Path(__file__).resolve(),
            cwd=tmp,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
            limit=2**20,
            env={
                k: os.environ[k]
                for k in ("PATH", "HOME", "TMPDIR", "LANG")
                if k in os.environ
            },
        )
        try:
            data = json.loads(await asyncio.wait_for(p.stdout.readline(), 30))
            if data["stock"] != 2 or data["profile"] != "so101-mujoco":
                raise RuntimeError("Start pose not verified")
            yield p, Path(tmp), data
        finally:
            if p.returncode is None:
                p.stdin.close()
                try:
                    await asyncio.wait_for(p.wait(), 4)
                except asyncio.TimeoutError:
                    os.killpg(p.pid, 15)
                    await p.wait()


def idle_scene():
    import base64, io
    import numpy as np
    from PIL import Image
    from flick import Arena, Trial, controller, mj, observer_camera

    with controller(Path.cwd(), flight.DEFAULT_HZ, sweep=True) as (work, url, process):
        a = Arena(
            work,
            posture=np.radians(flight.MODES["drop"].rest),
            drop_only=True,
            stocked=True,
        )
        a.reset()
        geometry = a.check_sweep()
        camera = observer_camera(a.m)
        with mj.Renderer(a.m, 480, 640) as renderer:
            renderer.update_scene(a.d, camera=camera)
            buf = io.BytesIO()
            Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=92)
        t = Trial(a, work, url, process)

        async def wait(trial):
            arm = await trial.state()
            if (
                arm.mode.value != "disabled"
                or max(abs(a.rest[-6:-1] - arm.measured_joints)) > 0.002
                or a.pads.intersection(a.contacts())
                or any(
                    np.linalg.norm(
                        a.d.joint(name + "_pose").qpos[:3] - [x, 0.117, 0.00842]
                    )
                    > 0.001
                    for name, x in [("pill", 0.032), ("spare", 0.064)]
                )
                or a.d.qvel.any()
            ):
                raise RuntimeError("Two-pill rest not confirmed")
            print(
                json.dumps(
                    dict(
                        image=base64.b64encode(buf.getvalue()).decode(),
                        stock=2,
                        profile="so101-mujoco",
                        degrees=np.degrees(a.rest[-6:]).round(2).tolist(),
                        sweep=dict(
                            **geometry,
                            radius_mm=round(1000 * flight.RIM_RADIUS, 2),
                            height_mm=round(1000 * flight.RIM_HEIGHT, 2),
                        ),
                    )
                ),
                flush=True,
            )
            # Idle physics is parked at the confirmed start. Each run gets its
            # own isolated plant, controller, and physical contact measurements.
            loop = asyncio.get_running_loop()
            closed = loop.create_future()

            def finish():
                if not closed.done():
                    closed.set_result(None)

            loop.add_reader(sys.stdin.fileno(), finish)
            try:
                while not closed.done():
                    done, _ = await asyncio.wait({closed}, timeout=2)
                    if not done and (await trial.state()).mode.value != "disabled":
                        raise RuntimeError("Unexpected power on idle simulator")
            finally:
                loop.remove_reader(sys.stdin.fileno())

        asyncio.run(t.session(wait))


if __name__ == "__main__":
    idle_scene()
