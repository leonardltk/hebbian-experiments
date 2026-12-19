"""Launch only our own bimanual simulator, capture the observations and exit."""

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from hebbian_rua import RuaClient
from optics import SIDES
from simulator import HERE, PYTHON, RUA, SERVER, alive, child

ROBOT = "so101-bimanual-mujoco"
PORT = 19125
MEDIA = 19225
URL = f"http://127.0.0.1:{PORT}"
ROOT = HERE.parent
PROFILE = "examples/mujoco_sim/profiles/bimanual.toml"


def configure(tmp):
    (tmp / "controllers").mkdir()
    settings = tmp / "server.json"
    settings.write_text(json.dumps({"files_directory": str(RUA)}))
    arms = {
        s: {"source": "profile", "profile": PROFILE, "profile_arm": s} for s in SIDES
    }
    controller = {
        "controller": "main",
        "revision": 1,
        "provisioning": {"deployment": {"mode": "simulator"}, "arms": arms},
    }
    (tmp / "controllers/main.json").write_text(json.dumps(controller))
    return [
        "--local-only-no-remote-cameras",
        "--config",
        str(settings),
        "--configuration-directory",
        str(tmp),
    ]


def validate(state):
    if state.robot != ROBOT or sorted(a.arm for a in state.arms) != list(SIDES):
        raise RuntimeError(f"Wrong simulator identity: {state.robot}")
    for a in state.arms:
        if (
            a.fault
            or a.active_trip
            or a.interlocks
            or a.mode.value not in {"disabled", "holding"}
        ):
            raise RuntimeError(
                f"Blocked {a.arm}: {a.fault}, {a.active_trip}, {a.interlocks}, {a.mode}"
            )
        if len(a.measured_joints) != 5:
            raise RuntimeError("Missing five joint measurements")


async def ready(server, processes):
    last = {}
    for _ in range(120):
        alive(*processes)
        try:
            state = await asyncio.wait_for(server.state(), 3)
        except (ConnectionError, OSError, TimeoutError):
            await asyncio.sleep(0.15)
            continue
        if state.robot != ROBOT:
            raise RuntimeError("Unexpected robot " + state.robot)
        stamps = {a.arm: a.sampled_unix_nano for a in state.arms}
        if last and all(stamps.get(s) and stamps[s] != last.get(s) for s in SIDES):
            validate(state)
            return state
        last = stamps
        await asyncio.sleep(0.1)
    raise TimeoutError("No fresh pair of arm samples")


async def capture(server, out, label):
    photos = {}
    for name in ["left_page", "right_page", "overview", "left_wrist", "right_wrist"]:
        frame = await server.camera_jpeg("sim_" + name)
        photos[name] = frame.jpeg
        (out / f"{label}-{name}.jpg").write_bytes(frame.jpeg)
    return photos


async def launch(tmp, out, args):
    for port in [PORT, MEDIA]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            sock.listen(1)
    env = {
        k: os.environ[k] for k in ["HOME", "PATH", "LANG", "TMPDIR"] if k in os.environ
    }
    env.update(
        PYTHON_DOTENV_DISABLED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        DRAW_OUTPUT=str(out),
        RUA_API_URL=URL,
    )
    options = configure(tmp)
    setup = await asyncio.to_thread(
        subprocess.check_output,
        [SERVER, "check-setup", *options],
        env=env,
        cwd=tmp,
        timeout=25,
    )
    if set(json.loads(setup)["groups"]) != {"main"}:
        raise RuntimeError("Controller check failed")
    work = tmp / "r"
    work.mkdir()
    command = [
        SERVER,
        "serve",
        *options,
        "--work-directory",
        str(work),
        "--http-address",
        f"127.0.0.1:{PORT}",
        "--media-address",
        f"127.0.0.1:{MEDIA}",
        "--simulator-connect-seconds",
        "50",
    ]
    # Shut down RUA before unplugging its two simulated plants.
    with ExitStack() as fixtures, child(command, tmp, env) as native:
        for _ in range(300):
            alive(native)
            if all((work / f"{s}.plant.sock").is_socket() for s in SIDES):
                break
            await asyncio.sleep(0.1)
        else:
            raise TimeoutError("Missing simulation sockets")
        if sorted(json.loads((work / ".simulator-arms.json").read_text())) != list(
            SIDES
        ):
            raise RuntimeError("Wrong simulator arm manifest")
        sim = fixtures.enter_context(
            child(
                [PYTHON, "-B", HERE / "duet_fixture.py", "--socket-directory", work],
                tmp,
                env,
            )
        )
        async with RuaClient(URL) as server:
            processes = (native, sim)
            state = await ready(server, processes)
            print(
                "READY",
                URL,
                state.robot,
                [(a.arm, a.measured_joints) for a in state.arms],
                flush=True,
            )
            (out / "identity.json").write_text(
                json.dumps(
                    {
                        "robot": state.robot,
                        "arms": {
                            a.arm: {
                                "joints": a.measured_joints,
                                "base": a.base_pose.model_dump(),
                                "stamp": a.model_dump(mode="json")["sampled_unix_nano"],
                            }
                            for a in state.arms
                        },
                    },
                    indent=2,
                )
            )
            photos = await capture(server, out, "00")
            print("Cameras", list(photos), flush=True)
            if not args.inspect:
                from conductor import perform

                if args.live:
                    display = fixtures.enter_context(
                        child(
                            [PYTHON, "-B", HERE / "stage.py", out, "--live"], tmp, env
                        )
                    )
                async with server.session(record=False):
                    await perform(
                        server,
                        tmp,
                        out,
                        photos,
                        args,
                        lambda: ready(server, processes),
                        capture,
                    )
                if args.live and await asyncio.to_thread(display.wait, 8) != 0:
                    raise RuntimeError("Display failed")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Write a file-only live display in the new artifact folder",
    )
    parser.add_argument("--left", choices=["wide", "compact"], default="wide")
    parser.add_argument("--right", choices=["outer", "inner"], default="outer")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.live and (args.probe or args.inspect):
        parser.error("Live mode is for the full duet")
    if Path(args.name).name != args.name or args.name in (".", "..", ""):
        parser.error("Choose a new folder name")
    out = ROOT / "artifacts" / args.name
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    if args.live:
        (out / "live.html").write_bytes((HERE / "live.html").read_bytes())
        print("Open this local display:", (out / "live.html").as_uri(), flush=True)
    os.environ.pop("RUA_ROBOT", None)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".d") as tmp:
        async with asyncio.timeout(210):
            await launch(Path(tmp), out, args)
    duration = round(time.monotonic() - started, 2)
    (out / "elapsed.json").write_text(json.dumps({"wall_seconds": duration}))
    if not args.inspect and not args.probe:
        from evidence import analyze

        result = analyze(out)
        (out / "evidence.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"Verified in {duration}s", result["arms"], flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
