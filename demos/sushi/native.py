"""Run a bounded session against a new loopback-only RUA simulation."""

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
)

from experiments.simulator import PYTHON, SERVER, alive, child, configure, wait_ready
from kitchen import GRIP_OFFSET, ROOT, check_profile
from measure import audit, read

URL = "http://127.0.0.1:19121"


def guard(state):
    if state.robot != "so101-mujoco" or [a.arm for a in state.arms] != ["arm"]:
        raise RuntimeError("Simulator identity changed")
    arm = state.arms[0]
    if (
        arm.fault
        or arm.interlocks
        or arm.active_trip
        or len(arm.measured_joints or []) != 5
    ):
        raise RuntimeError("Missing feedback or controller not ready")
    return arm


async def perform(client, out, server, sim):
    before = await wait_ready(client, server, sim)
    print(
        "Verified so101-mujoco / arm, fresh samples", before.measured_joints, flush=True
    )
    plan = json.loads((out / "path.json").read_text())
    if (
        max(
            abs(x - y)
            for x, y in zip(
                guard(await client.state()).measured_joints, plan[0][1], strict=True
            )
        )
        > 0.005
    ):
        raise RuntimeError("Plant differs from planned start")
    async with client.session(record=False):
        arm = client.arm("arm")
        enabled = await arm.enable()
        if not enabled.completed:
            raise RuntimeError(enabled)
        with (out / "commands.jsonl").open("x", buffering=1) as log:
            for name, goal, g in plan[1:]:
                alive(server, sim)
                state = await client.state()
                guard(state)
                if name in ("open", "pinch", "release"):
                    cmd = JobGripper(gripper_opening=g / 1.5, max_joint_speed=0.45)
                else:
                    cmd = JobMove(goal=JobJointsGoal(joints=goal), max_joint_speed=0.55)
                result = await arm.run_job([cmd], purpose="Simulated mat " + name)
                after = guard(await client.state())
                log.write(
                    json.dumps(
                        {
                            "phase": name,
                            "robot": state.robot,
                            "cmd": cmd.model_dump(mode="json"),
                            "status": result.phase.model_dump(mode="json"),
                            "joints": after.measured_joints,
                            "gripper": after.gripper_opening,
                            "mode": str(after.mode),
                        }
                    )
                    + "\n"
                )
                if not isinstance(
                    result.phase, JobRunCompleted
                ):  # RUA job result is a tagged union.
                    raise RuntimeError(f"Stopped at {name} {result.phase}")  # noqa: TRY004
                r = read(out / "trace.jsonl")[-1]
                print(
                    f"{r['t']:5.2f}s   {name:9}   filling {r['rice'][0]:5.1f} mm   jaws {int(r['moving']) + int(r['fixed'])}/2   tab z {r['tab'][2]:5.1f} mm   fold {sum(r['deg']):5.1f}°",
                    flush=True,
                )
        await asyncio.sleep(1.0)
        end = guard(await client.state())
        if str(end.mode) != "holding":
            raise RuntimeError("Controller did not finish in holding")
        (out / "final.json").write_text(
            json.dumps(
                {
                    "mode": str(end.mode),
                    "arm": end.arm,
                    "measured": end.measured_joints,
                    "opening": end.gripper_opening,
                    "completed": len(plan) - 1,
                    "record": False,
                    "interlocks": False,
                    "fault": False,
                },
                indent=2,
            )
            + "\n"
        )


async def run(tmp, out, miss_mm):
    check_profile()
    for port in (19121, 19221):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    options = configure(tmp)
    work = tmp / "w"
    work.mkdir()
    env = {k: os.environ[k] for k in ("HOME", "PATH", "LANG") if k in os.environ}
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHON_DOTENV_DISABLED="1",
        RUA_API_URL=URL,
        TMPDIR=str(tmp),
    )
    setup = await asyncio.to_thread(
        subprocess.run,
        [SERVER, "check-setup", *options],
        cwd=tmp,
        env=env,
        timeout=15,
        check=True,
        capture_output=True,
    )
    if set(json.loads(setup.stdout)["groups"]) != {"main"}:
        raise RuntimeError("Unexpected controller")
    cmd = [
        SERVER,
        "serve",
        *options,
        "--work-directory",
        work,
        "--http-address",
        "127.0.0.1:19121",
        "--media-address",
        "127.0.0.1:19221",
        "--simulator-connect-seconds",
        "30",
    ]
    with child(cmd, tmp, env) as server:
        async with asyncio.timeout(20):
            while not (work / "arm.plant.sock").is_socket():
                alive(server)
                await asyncio.sleep(0.1)
        if json.loads((work / ".simulator-arms.json").read_text()) != ["arm"]:
            raise RuntimeError("Unexpected simulator manifest")
        with child(
            [PYTHON, ROOT / "plant.py", work, out, str(miss_mm)], tmp, env
        ) as sim:
            async with RuaClient(URL) as client:
                await perform(client, out, server, sim)
            # Close the server before the socket plant so a normal exit doesn't report a lost simulator.
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                await asyncio.to_thread(server.wait, timeout=5)
            # Closing the controller disconnects the plant. Reap that process before
            # leaving child(), avoiding a process-group signal to an exiting plant.
            if await asyncio.to_thread(sim.wait, timeout=5) != 0:
                raise RuntimeError("Plant did not exit cleanly")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("name", help="fresh run name under artifacts")
    args.add_argument(
        "--miss", action="store_true", help="deliberate 6 mm error in the approach"
    )
    args.add_argument(
        "--view", action="store_true", help="show the live MuJoCo state in ffplay"
    )
    options = args.parse_args()
    name = options.name
    if not name.replace("-", "").isalnum():
        args.error("use letters, digits, dashes")
    out = ROOT / "artifacts" / name
    out.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    os.environ.pop("RUA_ROBOT", None)
    (out / "config.json").write_text(
        json.dumps(
            {
                "mode": "native",
                "edge_mm": 174,
                "grip_offset_mm": GRIP_OFFSET * 1000,
                "offset_error_mm": -6 if options.miss else 0,
                "simulator": URL,
                "viewer": "127.0.0.1:19221",
            }
        )
        + "\n"
    )
    view_env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "LANG", "SDL_VIDEODRIVER", "SDL_AUDIODRIVER")
        if k in os.environ
    }
    view_env["PYTHONDONTWRITEBYTECODE"] = "1"
    show = (
        child([PYTHON, ROOT / "movie.py", name, "--live"], ROOT, view_env)
        if options.view
        else nullcontext()
    )
    with show as viewer:
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".s") as tmp:
            asyncio.run(
                asyncio.wait_for(
                    run(Path(tmp), out, -6 if options.miss else 0), timeout=95
                )
            )
        result = audit(out)
        if viewer is not None and viewer.wait(timeout=12) != 0:
            print("Viewer closed early. Replay the saved trace instead.")
        if not result["passed"]:
            raise SystemExit("Fold failed")
