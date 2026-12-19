"""Bounded run of one fresh RUA + stock MuJoCo instance, no hardware option."""

import asyncio
import gzip
import json
import os
import socket
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import time_ns

import numpy as np
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
    JobWaypoint,
)

from experiments.simulator import (
    FIXTURE,
    PYTHON,
    SERVER,
    alive,
    child,
    configure,
    wait_ready,
)
from movement import JOINTS, model_path

HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 19122
VIEWER_PORT = 19222
URL = f"http://{HOST}:{PORT}"


def audit(state, *, ready=False):
    if (
        state.robot != "so101-mujoco"
        or [a.arm for a in state.arms] != ["arm"]
        or state.joint_names != JOINTS
    ):
        raise RuntimeError("Unexpected robot, arm or joints. Refusing motion.")
    (a,) = state.arms
    if (
        a.fault
        or a.active_trip
        or a.interlocks
        or not a.sampled_unix_nano
        or a.tool is None
    ):
        raise RuntimeError(
            f"Simulator unavailable: {a.fault}, {a.active_trip}, {a.interlocks}"
        )
    if ready and a.mode.value not in ("disabled", "holding"):
        raise RuntimeError("Arm busy or unavailable.")
    if len(a.measured_joints) != 5 or not np.all(np.isfinite(a.measured_joints)):
        raise RuntimeError("Bad arm feedback.")
    return a


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def action(knots, q):
    goals = [JobJointsGoal(joints=row.tolist()) for row in q]
    via = [
        JobWaypoint(at=g, at_seconds=float(t))
        for g, t in zip(goals[1:-1], knots[1:-1], strict=True)
    ]
    return JobMove(
        goal=goals[-1], at_seconds=float(knots[-1]), waypoints=via, max_joint_speed=1.25
    )


def save_run(output, name, job):
    (output / f"{name}.json").write_text(job.model_dump_json(indent=2) + "\n")
    completed = isinstance(job.phase, JobRunCompleted)
    if not completed:
        raise RuntimeError(f"{name} failed: {job.phase}")


async def wait_holding(client):
    # The job result can arrive before the matching state stream update.
    for _ in range(80):
        state = await client.state()
        if audit(state).mode.value == "holding":
            return state
        await asyncio.sleep(0.02)
    raise RuntimeError("No holding feedback after job completion.")


async def perform(client, output, knots, q):
    arm = client.arm("arm")
    initial = await client.state()
    a = audit(initial, ready=True)
    (output / "identity.json").write_text(initial.model_dump_json(indent=2) + "\n")
    print(f"Verified {initial.robot} / {a.arm} / {a.mode.value} on {URL}", flush=True)
    async with client.session(record=False):
        a = audit(await client.state(), ready=True)
        if a.mode.value == "disabled":
            enabled = await arm.enable(expected_revision=a.revision)
            if not enabled.completed:
                raise RuntimeError(f"Enable failed: {enabled}")
        a = audit(await wait_holding(client), ready=True)
        pre = await arm.run_job(
            [JobMove(goal=JobJointsGoal(joints=q[0].tolist()), max_joint_speed=1.0)],
            expected_revision=a.revision,
            purpose="Take the opening pose",
        )
        save_run(output, "opening", pre)
        move = action(knots, q)
        a = audit(await wait_holding(client), ready=True)
        print(
            f"Opening pose ready. Playing {len(knots) - 1} sections, {knots[-1]:.2f} s requested.",
            flush=True,
        )
        with (output / "feedback.jsonl").open("w", buffering=1) as f:
            start = time_ns()
            job = asyncio.create_task(
                arm.run_job(
                    [move],
                    expected_revision=a.revision,
                    purpose="Imitate the local marker clip",
                )
            )
            last = 0
            try:
                for _ in range(11000):
                    stamp = int(a.sampled_unix_nano.root)
                    if stamp > last:
                        last = stamp
                        sample = {
                            "t": (stamp - start) / 1e9,
                            "stamp_ns": stamp,
                            "q": a.measured_joints,
                            "command": a.commanded_joints,
                            "xyz": a.tool.position,
                            "gripper": a.gripper_opening,
                            "mode": a.mode.value,
                        }
                        f.write(json.dumps(sample, allow_nan=False) + "\n")
                    if job.done():
                        break
                    await asyncio.sleep(0.006)
                    a = audit(await client.state())
                else:
                    raise TimeoutError(
                        "No terminal job status within the observation budget."
                    )
                result = await job
                elapsed = (time_ns() - start) / 1e9
                save_run(output, "dance", result)
            finally:
                if not job.done():
                    job.cancel()
                    await asyncio.gather(job, return_exceptions=True)
        final = await wait_holding(client)
        audit(final, ready=True)
        (output / "final.json").write_text(final.model_dump_json(indent=2) + "\n")
        dump(output / "clock.json", {"start_unix_ns": start, "job_return_s": elapsed})
        print(
            f"RUA job {result.id} completed in {elapsed:.3f} s, {final.arms[0].mode.value}.",
            flush=True,
        )

        # The stock shutdown defaults to 2.5 rad/s. Return gently before release.
        a = audit(final, ready=True)
        if not a.rest_pose:
            raise RuntimeError("Missing enable-time rest pose.")
        back = await arm.run_job(
            [JobMove(goal=JobJointsGoal(joints=a.rest_pose), max_joint_speed=0.75)],
            expected_revision=a.revision,
            purpose="Return slowly to simulated rest",
        )
        save_run(output, "return", back)
        a = audit(await wait_holding(client), ready=True)
        off = await arm.disable(expected_revision=a.revision)
        if not off.completed:
            raise RuntimeError(f"Disable failed: {off}")
        for _ in range(60):
            state = await client.state()
            if audit(state).mode.value == "disabled":
                (output / "disabled.json").write_text(
                    state.model_dump_json(indent=2) + "\n"
                )
                print("At rest, disabled.", flush=True)
                return
            await asyncio.sleep(0.02)
        raise RuntimeError("Missing disabled feedback.")


async def launch(directory, output, knots, q):
    # Never attach to another session. Reserve only the two assigned loopback ports.
    for port in (PORT, VIEWER_PORT):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((HOST, port))
            sock.listen(1)
    model_path()
    if os.getenv("RUA_ROBOT"):
        raise RuntimeError("Unset RUA_ROBOT or use dance.sh.")
    env = {k: os.environ[k] for k in ("PATH", "LANG") if k in os.environ}
    env.update(
        HOME=str(directory),
        TMPDIR=str(directory),
        PYTHON_DOTENV_DISABLED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        RUA_API_URL=URL,
    )
    options = configure(directory)
    checked = await asyncio.to_thread(
        subprocess.run,
        [SERVER, "check-setup", *options],
        env=env,
        cwd=directory,
        check=True,
        stdout=subprocess.PIPE,
        timeout=12,
    )
    if set(json.loads(checked.stdout)["groups"]) != {"main"}:
        raise RuntimeError("Expected only the main simulated controller.")
    work = directory / "r"
    work.mkdir()
    cmd = [
        SERVER,
        "serve",
        *options,
        "--work-directory",
        str(work),
        "--trace-directory",
        str(directory / "traces"),
        "--http-address",
        f"{HOST}:{PORT}",
        "--media-address",
        f"{HOST}:{VIEWER_PORT}",
        "--simulator-connect-seconds",
        "30",
    ]
    with (
        (output / "server.log").open("w") as log,
        ExitStack() as plants,
        child(cmd, directory, env, log=log) as server,
    ):
        async with asyncio.timeout(15):
            while not (work / "arm.plant.sock").is_socket():
                alive(server)
                await asyncio.sleep(0.10)
        if json.loads((work / ".simulator-arms.json").read_text()) != ["arm"]:
            raise RuntimeError("Unexpected simulator manifest.")
        config = json.loads((work / "arm.json").read_text())
        if not config.get("sim_plant") or config["server"]["joint_names"] != JOINTS:
            raise RuntimeError("A simulated SO-101 plant is required.")
        if np.any(q < np.array(config["lower_limits"]) + 0.05) or np.any(
            q > np.array(config["upper_limits"]) - 0.05
        ):
            raise ValueError("Pose outside the buffered simulator limits.")
        plant = plants.enter_context(
            child(
                [PYTHON, "-B", FIXTURE, "--socket-directory", str(work)],
                directory,
                env,
                log=log,
                allow_exit=True,
            )
        )
        async with RuaClient(URL) as client:
            async with asyncio.timeout(30):
                await wait_ready(client, server, plant)
            alive(server, plant)
            async with asyncio.timeout(70):
                await perform(client, output, knots, q)


def simulate(output, knots, q):
    # The short directory also keeps Darwin's Unix domain socket paths under 104 bytes.
    with tempfile.TemporaryDirectory(prefix=".d", dir=HERE) as directory:
        try:
            asyncio.run(launch(Path(directory), output, knots, q))
        finally:
            traces = list((Path(directory) / "traces/main").glob("controller*jsonl"))
            if len(traces) == 1:
                with gzip.open(output / "cycles.jsonl.gz", "wb") as target:
                    target.write(traces[0].read_bytes())
    logs = (output / "server.log").read_text().splitlines()
    (status,) = [json.loads(line) for line in logs if line.startswith('{"arm":')]
    if status["tripped"] or status["trace"]["error"] or status["trace"]["dropped"]:
        raise RuntimeError(f"Bad shutdown or incomplete trace: {status}")
