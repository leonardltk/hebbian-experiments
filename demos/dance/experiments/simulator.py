"""Launch Hebbian's real single-arm MuJoCo fixture. Never attach to a running server."""

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

from hebbian_rua import RuaClient
from PIL import Image

HERE = Path(__file__).resolve().parent
RUA = (Path(__file__).resolve().parents[4] / "rua")
SERVER = RUA / "target/debug/hebbian-rua-server"
PYTHON = RUA / ".venv/bin/python"
FIXTURE = RUA / "examples/mujoco_sim/run.py"
PROFILE = "examples/mujoco_sim/profiles/single.toml"
ARTIFACTS = HERE / "artifacts"


def configure(directory: Path) -> list[str]:
    # The pinned server keeps controller records separate from server settings.
    (directory / "controllers").mkdir()
    settings = directory / "server.json"
    settings.write_text(json.dumps({"files_directory": str(RUA)}))
    controller = {
        "controller": "main",
        "revision": 1,
        "provisioning": {
            "deployment": {"mode": "simulator"},
            "arms": {
                "arm": {"source": "profile", "profile": PROFILE, "profile_arm": "arm"}
            },
        },
    }
    (directory / "controllers/main.json").write_text(json.dumps(controller))
    return [
        "--local-only-no-remote-cameras",
        "--config",
        str(settings),
        "--configuration-directory",
        str(directory),
    ]


@contextmanager
def child(command, cwd, env, *, log=None, allow_exit=False):
    process = subprocess.Popen(
        command, cwd=cwd, env=env, start_new_session=True, stdout=log, stderr=log
    )
    try:
        yield process
    finally:
        # A plant exits after its server disconnects. Reap it before signalling
        # to avoid racing a process group that is already disappearing.
        if allow_exit:
            try:
                process.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                pass
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def alive(*processes):
    for process in processes:
        if process.poll() is not None:
            raise RuntimeError(f"{process.args[0]} exited with {process.returncode}")


async def wait_ready(client, server, simulator):
    previous = None
    async with asyncio.timeout(125):
        while True:
            alive(server, simulator)
            try:
                state = await client.state()
            except (ConnectionError, OSError):
                await asyncio.sleep(0.25)
                continue
            if state.robot != "so101-mujoco" or [a.arm for a in state.arms] != ["arm"]:
                raise RuntimeError("Unexpected profile or arm. Refusing motion.")
            arm = state.arms[0]
            stamp = arm.sampled_unix_nano
            if previous and stamp and stamp != previous and arm.measured_joints:
                if arm.fault or arm.active_trip or arm.interlocks:
                    raise RuntimeError(
                        f"Arm unavailable: {arm.fault} {arm.active_trip} {arm.interlocks}"
                    )
                return arm
            previous = stamp
            await asyncio.sleep(0.15)


async def verify(client, env, directory, before):
    print("Before", before.measured_joints, before.gripper_opening, flush=True)
    # Run the unmodified upstream example in an isolated working directory.
    proc = await asyncio.create_subprocess_exec(
        PYTHON,
        RUA / "examples/python/hello_robot.py",
        "--no-record",
        cwd=directory,
        env=env,
    )
    try:
        if await asyncio.wait_for(proc.wait(), 50) != 0:
            raise RuntimeError("hello_robot failed")
    finally:
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()
    after = (await client.state()).arms[0]
    print("After", after.measured_joints, after.gripper_opening, flush=True)
    delta = max(
        abs(x - y)
        for x, y in zip(before.measured_joints, after.measured_joints, strict=True)
    )
    if delta < 0.01 or after.gripper_opening is None or after.gripper_opening < 0.85:
        raise RuntimeError("No measured arm displacement or open gripper")
    await save_snapshots(client, ARTIFACTS)
    print("Verified motion, open gripper and both cameras.", flush=True)


async def save_snapshots(client: RuaClient, output: Path):
    output.mkdir(exist_ok=True, parents=True)
    for name in ("sim_overview", "sim_wrist"):
        data = (await client.camera_jpeg(name)).jpeg
        with Image.open(BytesIO(data)) as image:
            image.load()
            low, high = image.convert("L").getextrema()
            if image.format != "JPEG" or low == high:
                raise RuntimeError(f"Invalid frame from {name}")
            print(name, image.size, len(data), "bytes", flush=True)
        (output / f"{name}.jpg").write_bytes(data)


async def launch(directory: Path, args):
    address = f"127.0.0.1:{args.port}"
    url = f"http://{address}"
    # RUA forwards camera requests to the configured port, even if it is zero.
    with socket.socket() as sock, socket.socket() as media:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
        sock.listen(1)
        media.bind(("127.0.0.1", 0))
        media_port = media.getsockname()[1]
    # The server searches parent directories for dotenv files. Run it under /tmp.
    env = {
        key: os.environ[key]
        for key in ("HOME", "PATH", "LANG", "TMPDIR")
        if key in os.environ
    }
    env.update(RUA_API_URL=url, PYTHON_DOTENV_DISABLED="1", PYTHONUNBUFFERED="1")
    fixture = FIXTURE
    if args.drawing:
        output = args.drawing.resolve()
        output.mkdir(parents=True, exist_ok=False)
        if args.pickup:
            env["DRAW_PICKUP"] = "1"
        env["DRAW_OUTPUT"] = str(output)
        fixture = HERE / "drawing_fixture.py"
    options = configure(directory)
    checked = await asyncio.to_thread(
        subprocess.run,
        [SERVER, "check-setup", *options],
        env=env,
        cwd=directory,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    if set(json.loads(checked.stdout)["groups"]) != {"main"}:
        raise RuntimeError("Missing simulated controller")
    work = directory / "run"
    work.mkdir()
    command = [
        SERVER,
        "serve",
        *options,
        "--work-directory",
        str(work),
        "--http-address",
        address,
        "--media-address",
        f"127.0.0.1:{media_port}",
        "--simulator-connect-seconds",
        "120",
    ]
    with child(command, directory, env) as server:
        async with asyncio.timeout(40):
            while not (work / "arm.plant.sock").is_socket():
                alive(server)
                await asyncio.sleep(0.1)
        if json.loads((work / ".simulator-arms.json").read_text()) != ["arm"]:
            raise RuntimeError("Unexpected simulator manifest")
        print(f"Simulator socket ready at {work}", flush=True)
        with child(
            [PYTHON, fixture, "--socket-directory", str(work)], directory, env
        ) as simulator:
            async with RuaClient(url) as client:
                arm = await wait_ready(client, server, simulator)
                print("READY", url, "so101-mujoco", arm.measured_joints, flush=True)
                if args.verify:
                    await verify(client, env, directory, arm)
                if args.once:
                    return
                print("Ready for clients. Press Ctrl-C to stop.", flush=True)
                while True:
                    alive(server, simulator)
                    await asyncio.sleep(1)


if __name__ == "__main__":
    # Background shells can start Python with SIGINT ignored. Restore Ctrl-C so
    # asyncio unwinds both child contexts when the workspace stop command runs.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8792, type=int)
    parser.add_argument(
        "--verify", action="store_true", help="Exercise the arm and save two JPEGs."
    )
    parser.add_argument(
        "--once", action="store_true", help="Exit after startup checks or verification."
    )
    parser.add_argument(
        "--drawing", type=Path, help="Fresh output directory for a drawing scene"
    )
    parser.add_argument("--pickup", action="store_true")
    args = parser.parse_args()
    if args.pickup and not args.drawing:
        parser.error("--pickup requires --drawing DIR")
    if not 1 <= args.port <= 65535:
        parser.error("Choose a nonzero TCP port.")
    os.environ.pop("RUA_ROBOT", None)
    if not all(p.is_file() for p in (PYTHON, SERVER, FIXTURE)):
        parser.error("Prepare the sibling rua checkout and native binaries first.")
    try:
        with tempfile.TemporaryDirectory(prefix="so101-", dir="/tmp") as tmp:
            asyncio.run(launch(Path(tmp), args))
    except KeyboardInterrupt:
        pass
