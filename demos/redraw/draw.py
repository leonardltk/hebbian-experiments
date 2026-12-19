"""Run exactly one bounded, private redraw on a fresh simulator. No external client mode."""

import argparse
import asyncio
import json
import os
import signal
import tempfile
import time
from pathlib import Path

from planner import HERE, Planner  # isort: skip
import simulator
from arm_config import load_server_arms
from hebbian_rua.client.contract.server_api import (
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
    JobWaypoint,
)

PORT = 19123


def guard(state, names):
    if (
        state.robot != "so101-mujoco"
        or [a.arm for a in state.arms] != ["arm"]
        or list(state.joint_names) != names
    ):
        raise RuntimeError(
            f"Unexpected simulator {state.robot}, joints {state.joint_names}"
        )
    a = state.arms[0]
    if (
        a.mode.value not in ("disabled", "holding")
        or a.active_trip
        or a.fault
        or a.interlocks
        or not a.sampled_unix_nano
        or len(a.measured_joints or []) != 5
    ):
        raise RuntimeError(f"Arm unavailable {a}")
    return a


async def holding(client, names):
    for _ in range(30):
        await asyncio.sleep(0.05)
        state = await client.state()
        if state.arms[0].mode.value == "holding" and not state.arms[0].active_command:
            return guard(state, names)
        if state.arms[0].fault or state.arms[0].active_trip:
            raise RuntimeError("fault during settling")
    raise RuntimeError("no idle hold after move")


async def run(source, out):
    os.environ.pop("RUA_ROBOT", None)
    planner = Planner()
    moves = planner.plan(json.loads(source.read_text())["strokes"])
    steps = [
        JobMove(
            goal=JobJointsGoal(joints=qs[-1]),
            waypoints=[JobWaypoint(at=JobJointsGoal(joints=q)) for q in qs[:-1]],
            max_joint_speed=speed,
        )
        for _, qs, speed in moves
    ]
    print(
        f"{len(steps)} moves, {sum(len(m[1]) for m in moves)} joint targets", flush=True
    )

    async def execute(client, work):
        cfg = load_server_arms(work)["arm"]
        if (
            cfg.sim_plant is None
            or cfg.server.joint_names != planner.names
            or not (work / "arm.plant.sock").is_socket()
        ):
            raise RuntimeError("no matching simulator plant")
        for _, qs, _ in moves:
            for q in qs:
                if not all(
                    l <= v <= h
                    for l, v, h in zip(
                        cfg.lower_limits, q, cfg.upper_limits, strict=True
                    )
                ):
                    raise ValueError("out of profile")
        first = guard(await client.state(), planner.names)
        await asyncio.sleep(0.2)
        state = await client.state()
        before = guard(state, planner.names)
        if before.sampled_unix_nano == first.sampled_unix_nano:
            raise RuntimeError("stale feedback")
        record = {
            "profile": state.robot,
            "arm": before.arm,
            "joints": planner.names,
            "driver": "sim_plant",
            "before": before.measured_joints,
            "stamps": [first.sampled_unix_nano.root, before.sampled_unix_nano.root],
        }
        (out / "model.json").write_text(cfg.model_dump_json(indent=2))
        (out / "plan.json").write_text(json.dumps(moves, indent=1))
        (out / "identity.json").write_text(json.dumps(record, indent=2))
        print("Verified", record, flush=True)
        async with client.session(record=False):
            arm = client.arm("arm")
            before = guard(await client.state(), planner.names)
            if before.mode.value == "disabled":
                enabled = await arm.enable()
                if not enabled.completed:
                    raise RuntimeError(f"Cannot enable: {enabled}")
            await holding(client, planner.names)
            start = time.monotonic()
            try:
                job = await arm.run_job(
                    steps, purpose="Trace recovered motion on the simulated sheet"
                )
                phase = job.phase.model_dump(mode="json")
                (out / "phase.json").write_text(json.dumps(phase, indent=2))
                print("Job", phase, flush=True)
                if not isinstance(job.phase, JobRunCompleted):
                    raise RuntimeError(f"Incomplete: {phase}")  # noqa: TRY004 - remote job failure
                after = await holding(client, planner.names)
                record.update(
                    after=after.measured_joints,
                    mode=after.mode.value,
                    seconds=round(time.monotonic() - start, 3),
                    phase=phase,
                )
                (out / "result.json").write_text(json.dumps(record, indent=2))
            finally:
                await simulator.save_snapshots(client, out)

    args = argparse.Namespace(port=PORT, drawing=out, pickup=False)
    with tempfile.TemporaryDirectory(prefix="redraw-", dir="/tmp") as tmp:
        async with asyncio.timeout(150):
            await simulator.launch(Path(tmp), args, on_ready=execute)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovered", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(HERE / "artifacts"):
        parser.error("write to a fresh subdirectory of artifacts/")
    asyncio.run(run(args.recovered, out))
