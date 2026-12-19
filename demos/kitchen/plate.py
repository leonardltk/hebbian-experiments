"""Run one new local RUA simulator per order. No hardware or remote mode."""

import argparse
import asyncio
import json
import math
import os
import signal
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
)

from experiments.simulator import PYTHON, SERVER, alive, configure, wait_ready
from orders import MENU, ROOT, listen, parse
from recipe import FOOD_R, HOME, PLATE, PLATE_R, sweep

ADDRESS = "127.0.0.1:19124"
MEDIA = "127.0.0.1:19224"
URL = "http://" + ADDRESS


@contextmanager
def service(command, cwd, env, log):
    with log.open("w") as stream:
        proc = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield proc
        finally:
            # The fixture naturally exits when the server closes its socket.
            try:
                proc.wait(timeout=0.75)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=4)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def guard(state, *, polling=False):
    if state.robot != "so101-mujoco" or [a.arm for a in state.arms] != ["arm"]:
        raise RuntimeError("Expected the single simulated SO-101. Refusing motion.")
    arm = state.arms[0]
    if (
        arm.fault
        or arm.active_trip
        or arm.interlocks
        or (
            arm.mode.value not in ("disabled", "holding")
            and not (polling and arm.mode.value == "moving")
        )
        or arm.measured_joints is None
        or len(arm.measured_joints) != 5
        or not all(map(math.isfinite, arm.measured_joints))
    ):
        raise RuntimeError(
            f"Unsafe simulator state: {arm.mode} {arm.fault} {arm.active_trip} {arm.interlocks}"
        )
    return arm


async def await_mode(client, mode):
    # A job result can arrive before the corresponding state-stream update.
    for _ in range(20):
        arm = guard(await client.state(), polling=True)
        if arm.mode.value == mode:
            return arm
        await asyncio.sleep(0.05)
    raise RuntimeError(f"Expected {mode}, saw {arm.mode.value}")


async def act(client, ticket, out, event, wait_for_display):
    before = guard(await client.state())
    event(
        "verified",
        robot="so101-mujoco",
        mode=before.mode.value,
        joints=before.measured_joints,
    )
    if (
        before.mode.value != "disabled"
        or math.dist(before.measured_joints, HOME) > 0.02
    ):
        raise RuntimeError("Unexpected fresh simulator pose")
    if wait_for_display:
        for _ in range(400):
            if (out / "display.ready").is_file():
                break
            await asyncio.sleep(0.05)
        else:
            raise TimeoutError("Display not ready. Refusing motion.")
        if guard(await client.state()).mode.value != "disabled":
            raise RuntimeError("Arm unexpectedly enabled")
    if ticket.clarify:
        event("clarify", question=ticket.clarify)
        await asyncio.sleep(0.8)
    else:
        async with client.session(record=False):
            arm = client.arm("arm")
            guard(await client.state())
            result = await arm.enable()
            if not result.completed:
                raise RuntimeError(f"Enable failed: {result}")
            event("enabled")
            for item in ticket.items:
                await await_mode(client, "holding")
                plan = sweep(item)
                steps = [
                    JobMove(goal=JobJointsGoal(joints=joints), max_joint_speed=speed)
                    for phase, joints, speed in plan
                ]
                event("start", item=item, plan=plan)
                job = await arm.run_job(
                    steps, purpose="Slide simulated " + item + " onto plate"
                )
                event("result", item=item, phase=job.phase.model_dump(mode="json"))
                if job.phase.state != "completed" or not isinstance(
                    job.phase, JobRunCompleted
                ):
                    raise RuntimeError(f"Sweep did not complete: {job.phase}")
            await await_mode(client, "holding")
            result = await arm.disable(immediately=True)
            if not result.completed:
                raise RuntimeError(f"Disable failed: {result}")
            event("disabled")
            await asyncio.sleep(0.6)
    final = guard(await client.state())
    event("done", mode=final.mode.value, joints=final.measured_joints)
    if final.mode.value != "disabled":
        raise RuntimeError("Arm still enabled")
    for name in ["sim_overview", "sim_wrist"]:
        jpeg = (await client.camera_jpeg(name)).jpeg
        (out / (name + ".jpg")).write_bytes(jpeg)


async def launch(ticket, out, tmp, event, wait_for_display):
    # Never attach to a running service, even if it claims to be the same robot.
    with socket.socket() as api, socket.socket() as camera:
        for sock, port in [(api, 19124), (camera, 19224)]:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            sock.listen(1)
    env = {
        key: os.environ[key] for key in ("HOME", "PATH", "LANG") if key in os.environ
    }
    env.update(
        RUA_API_URL=URL,
        PYTHON_DOTENV_DISABLED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        KITCHEN_OUT=str(out),
        TMPDIR=str(tmp),
    )
    opts = configure(tmp)
    setup = await asyncio.to_thread(
        subprocess.run,
        [SERVER, "check-setup", *opts],
        cwd=tmp,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=12,
    )
    if set(json.loads(setup.stdout)["groups"]) != {"main"}:
        raise RuntimeError("Unexpected server groups")
    work = tmp / "w"
    work.mkdir()
    cmd = [
        SERVER,
        "serve",
        *opts,
        "--work-directory",
        str(work),
        "--http-address",
        ADDRESS,
        "--media-address",
        MEDIA,
        "--simulator-connect-seconds",
        "25",
    ]
    with service(cmd, tmp, env, out / "rua.log") as server:
        for _ in range(150):
            if (work / "arm.plant.sock").is_socket():
                break
            alive(server)
            await asyncio.sleep(0.1)
        else:
            raise TimeoutError("No simulated arm socket")
        if json.loads((work / ".simulator-arms.json").read_text()) != ["arm"]:
            raise RuntimeError("Unexpected simulator manifest")
        with service(
            [PYTHON, ROOT / "fixture.py", work], tmp, env, out / "fixture.log"
        ) as fixture:
            async with RuaClient(URL) as client:
                await wait_ready(client, server, fixture)
                alive(server, fixture)
                await act(client, ticket, out, event, wait_for_display)
            # Let the controller exit before withdrawing its plant socket.
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    await asyncio.to_thread(server.wait, timeout=3)
                except subprocess.TimeoutExpired:
                    event("slow_shutdown")


def assess(ticket, out):
    rows = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    events = [
        json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()
    ]
    if len(rows) < 20:
        raise RuntimeError("Too few physics samples")
    result = {}
    for k in MENU:
        xy = [row["xyz"][k][:2] for row in rows]
        end = xy[-1]
        peak = max(math.dist(xy[0], p) for p in xy)
        support = sum(k in r["supported"] for r in rows[-10:])
        contact = sum(k in r["hits"] for r in rows)
        distance = math.dist(end, PLATE)
        initial = math.dist(xy[0], PLATE)
        movement = math.dist(xy[0], end)
        drift = max(math.dist(p, end) for p in xy[-10:])
        placed = distance + FOOD_R <= PLATE_R and support >= 8
        good = (
            placed and contact > 0 and movement >= 0.09
            if k in ticket.items
            else not placed and peak < 0.002 and contact == 0
        )
        result[k] = {
            "start_m": xy[0],
            "end_m": end,
            "delta_mm": round(movement * 1000, 3),
            "max_delta_mm": round(peak * 1000, 3),
            "contact_samples": contact,
            "plate_samples_last_10": support,
            "plate_distance_mm": round(distance * 1000, 2),
            "drift_last_10_mm": round(drift * 1000, 3),
            "plated": placed,
            "ok": good and drift < 0.001 and initial > PLATE_R + FOOD_R,
        }
    unexpected = sorted({s for row in rows for s in row["unexpected"]})
    started = [e["item"] for e in events if e["event"] == "start"]
    enabled = any(e["event"] == "enabled" for e in events)
    completed = [
        e["item"]
        for e in events
        if e["event"] == "result" and e["phase"]["state"] == "completed"
    ]
    excursion = max(math.dist(row["q"][-6:-1], HOME) for row in rows)
    ok = (
        events[0]["event"] == "verified"
        and events[0]["robot"] == "so101-mujoco"
        and events[-1]["event"] == "done"
        and events[-1]["mode"] == "disabled"
        and completed == list(ticket.items)
        and (excursion > 1.0 if ticket.items else excursion < 1e-4)
        and not unexpected
        and all(v["ok"] for v in result.values())
        and started == list(ticket.items)
        and enabled == bool(ticket.items)
    )
    return {
        "ok": ok,
        "transcript": ticket.transcript,
        "requested": ticket.items,
        "excluded": ticket.excluded,
        "clarify": ticket.clarify,
        "enabled": enabled,
        "jobs": started,
        "samples": len(rows),
        "sim_seconds": round(rows[-1]["t"] - rows[0]["t"], 3),
        "unexpected": unexpected,
        "props": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path, help="Synthetic sample WAV")
    source.add_argument("--text", help="Typed order")
    parser.add_argument("--decode-only", action="store_true")
    parser.add_argument(
        "--name", default=datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    )
    parser.add_argument(
        "--wait-for-display", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if not args.name or not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("Use a new simple run name")
    ticket, scores = listen(args.wav) if args.wav else (parse(args.text), [])
    print(json.dumps(ticket.as_dict(), ensure_ascii=False), flush=True)
    if args.decode_only:
        return 0
    out = ROOT / "artifacts" / args.name
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "order.json",
        dict(source="wav" if args.wav else "text", matches=scores, **ticket.as_dict()),
    )
    print("Evidence:", out, flush=True)

    def event(name, **kwargs):
        print(name, kwargs.get("item", ""), flush=True)
        with (out / "events.jsonl").open("a") as f:
            f.write(json.dumps(dict(event=name, **kwargs)) + "\n")

    async def run():
        async with asyncio.timeout(85):
            with tempfile.TemporaryDirectory(dir=ROOT, prefix="") as tmp:
                await launch(ticket, out, Path(tmp), event, args.wait_for_display)

    os.environ.pop("RUA_ROBOT", None)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(run())
        report = assess(ticket, out)
        write_json(out / "result.json", report)
        for key, prop in report["props"].items():
            print(
                f"{key:10}  {prop['delta_mm']:6.1f} mm   {prop['contact_samples']:3} contact samples   "
                f"{'on plate' if prop['plated'] else 'off plate'}"
            )
        print(
            "PASS" if report["ok"] else "FAIL",
            "·",
            report["sim_seconds"],
            "s simulated",
        )
        return 0 if report["ok"] else 1
    except BaseException as error:
        event("failure", error=repr(error))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
