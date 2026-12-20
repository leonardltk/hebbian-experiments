import asyncio, base64, json, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx2 as httpx
from dotenv import dotenv_values
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    JobMove,
    JobJointsGoal,
    JobGripper,
    JobRunCompleted,
)
from openai import AsyncOpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "hackathon"))
import voice
import transfer
from connection import fresh_state, require_simulator

HOST = "127.0.0.1:18893"
URL = "http://127.0.0.1:18892"
MODEL = "gpt-6.3-astra"
import intent

PROMPT, TOOL = intent.PROMPT, intent.TOOL
ACTIONS = ["wave", "nod", "center", *intent.JOINTS, "grip", "observe"]
state = dict(messages=[], busy=False, phase="Connecting", live=False)
history = []
task = None


def say(role, text):
    state["messages"].append([role, text])
    state["messages"] = state["messages"][-80:]


def identity():
    return subprocess.check_output(
        [ROOT / "simulate.sh", "status", "18892"], text=True, stderr=subprocess.DEVNULL
    )


async def check():
    if await asyncio.to_thread(identity) != launcher:
        raise RuntimeError("Simulator changed")
    s = await fresh_state(client)
    require_simulator(s)
    if (
        list(s.joint_names)
        != "shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll".split()
    ):
        raise RuntimeError("Joint mismatch")
    return s.arms[0]


def read(a):
    return dict(
        degrees=[round(x * 57.29578, 1) for x in a.measured_joints],
        grip=round(a.gripper_opening * 100),
    )


def plan(action, amount, speed, q):
    if (
        action not in ACTIONS
        or type(amount) != int
        or type(speed) != int
        or speed not in (1, 2, 3)
    ):
        raise ValueError
    if action == "observe":
        return []
    if action == "grip":
        if not 0 <= amount <= 100:
            raise ValueError
        return [JobGripper(gripper_opening=amount / 100)]

    def pose(x=0, y=0):
        return [x, -0.82, 0.32 + y, 0.46 + y, -x * 1.4]

    if action == "wave":
        targets = [pose(x) for x in (0.34, -0.34, 0.34, -0.34, 0)]
    elif action == "nod":
        targets = [pose(y=y) for y in (0, 0.26, 0)]
    elif action == "center":
        targets = [pose()]
    else:
        i = ACTIONS.index(action) - 3
        q = list(q)
        q[i] += amount / 57.29578
        if abs(amount) > 35 or abs(q[i]) > 1.9:
            raise ValueError
        targets = [q]
    return [
        JobMove(
            goal=JobJointsGoal(joints=t), max_joint_speed=[0.55, 1.0, 1.45][speed - 1]
        )
        for t in targets
    ]


recent = []


def world():
    _, s = transfer.telemetry(launcher)
    return dict(
        phase=state["phase"],
        live=state["live"],
        pill_location=transfer.location(s),
        objects={
            "cap": "purple shallow lid",
            "cup": "tall burgundy drinking vessel",
            "pill": "brown capsule",
        }
        if s
        else {},
        positions_mm={
            name: [round(x * 1000, 1) for x in s[name]]
            for name in ("pill", "cup", "cap")
        }
        if s
        else {},
        joint_order=intent.JOINTS,
        degrees=state.get("degrees"),
        grip=state.get("grip"),
        recent_actions=recent[-8:],
    )


async def run_plan(args, spoken=False):
    try:
        steps = intent.validate(args, world())
    except ValueError as error:
        return dict(completed=False, reason=str(error), finished=[])
    if args["ack"] and not spoken:
        say("arm", args["ack"][:180])
    done = []
    for index, item in enumerate(steps, 1):
        op, t, v, speed = (item[k] for k in intent.FIELDS)
        a = await check()
        snapshot = world()
        snapshot.update(read(a))
        start = snapshot["pill_location"]
        state["phase"] = f"Step {index}/{len(steps)} · {op} {t}"
        try:
            intent.validate(dict(ack="", steps=[item]), snapshot)
            if op in ("hold", "place"):
                result = await transfer.transfer(
                    sys.modules[__name__], "", "gripper" if op == "hold" else t
                )
            elif op == "toss":
                result = await transfer.toss(sys.modules[__name__], t, v, speed)
            elif op == "pause":
                await asyncio.sleep(v)
                result = dict(completed=True)
            elif op == "inspect":
                result = dict(completed=True)
            else:
                action = {
                    "gesture": t,
                    "opening": "grip",
                    "adjust": t,
                    "angle": "angle",
                    "hover": "hover",
                }[op]
                result = await execute(action, v, speed, "", t)
        except ValueError as e:
            result = dict(completed=False, reason=str(e) or "Invalid motion")
        if not result.get("completed"):
            return dict(
                completed=False,
                finished=done,
                failed_step=index,
                reason=result.get("reason", "Interrupted"),
                scene=world(),
            )
        end = world()
        end.update(read(await check()))
        record = dict(
            **item,
            before=start,
            after=end["pill_location"],
            degrees_before=snapshot["degrees"],
            degrees_after=end["degrees"],
            grip_before=snapshot["grip"],
            grip_after=end["grip"],
        )
        if op == "toss":
            record.update(result)
        done.append(record)
        if op not in ("inspect", "pause"):
            recent.append(record)
            del recent[:-8]
    return dict(completed=True, finished=done, scene=end)


async def execute(action, amount, speed, ack, target=None):
    a = await check()
    if action in ("angle", "hover"):
        if action == "hover":
            q = transfer.CARRY if target == "cup" else transfer.CAP_HIGH
        else:
            q = list(a.measured_joints)
            q[intent.JOINTS.index(target)] = amount / 57.29578
        steps = [
            JobMove(
                goal=JobJointsGoal(joints=q),
                max_joint_speed=[0.55, 1.0, 1.45][speed - 1],
            )
        ]
    else:
        steps = plan(action, amount, speed, a.measured_joints)
    if ack:
        say("arm", ack[:180])
    samples = [read(a)]
    for n, step in enumerate(steps, 1):
        state["phase"] = f"{action.title()} · {n} / {len(steps)}"
        a = await check()
        run = await arm.run_job([step], expected_revision=a.revision, purpose=action)
        if not isinstance(run.phase, JobRunCompleted):
            say("event", "Motion interrupted · " + run.phase.state)
            return dict(completed=False, measurements=samples)
        samples.append(read(await fresh_arm()))
    spread = max(
        max(axis) - min(axis) for axis in zip(*(s["degrees"] for s in samples))
    )
    say(
        "event",
        f"{action.title()} · "
        + (
            f"{samples[-1]['grip']}% open"
            if action == "grip"
            else f"{spread:.1f}° peak joint travel"
            if steps
            else "Feedback received"
        ),
    )
    return dict(
        completed=True,
        measurements=samples,
        pill_location=transfer.location(transfer.telemetry(launcher)[1]),
    )


async def fresh_arm():
    return (await fresh_state(client)).arms[0]


async def chat(text):
    global history
    messages = history + [dict(role="user", content=text)]
    try:
        async with asyncio.timeout(300):
            for i in range(2):
                state["phase"] = (
                    "GPT is thinking" if not i else "GPT is reviewing feedback"
                )
                r = await ai.responses.create(
                    model=MODEL,
                    input=messages,
                    instructions=PROMPT + " Current world: " + json.dumps(world()),
                    tools=[TOOL] if i == 0 else [],
                    parallel_tool_calls=False,
                    store=False,
                )
                if r.status != "completed":
                    raise RuntimeError
                messages.extend(r.output)
                calls = [x for x in r.output if x.type == "function_call"]
                if not calls:
                    if not r.output_text:
                        raise RuntimeError
                    say("arm", r.output_text)
                    history = (
                        history
                        + [
                            dict(role="user", content=text),
                            dict(role="assistant", content=r.output_text),
                        ]
                    )[-20:]
                    return
                [call] = calls
                if call.name != "simulate":
                    raise ValueError
                try:
                    result = await run_plan(json.loads(call.arguments))
                except ValueError:
                    result = {"error": "Outside allowed range. No motion confirmed."}
                messages.append(
                    dict(
                        type="function_call_output",
                        call_id=call.call_id,
                        output=json.dumps(result),
                    )
                )
    except (Exception, asyncio.CancelledError) as e:
        try:
            if (
                await asyncio.to_thread(identity) != launcher
                or not (await arm.stop()).completed
            ):
                raise RuntimeError
            status = "Stop confirmed"
        except Exception:
            status = "Stop unconfirmed"
        say(
            "event",
            status
            + (
                " · cancelled"
                if isinstance(e, asyncio.CancelledError)
                else f" · {type(e).__name__} {getattr(e, 'status_code', '')}"
            ),
        )
    finally:
        state.update(busy=False, phase="Ready")


async def voice_action(name, args):
    global task
    if name == "status":
        return world()
    if name == "stop":
        if not state["busy"]:
            return dict(idle=True)
        active = task
        await route("/stop", b"")
        await asyncio.gather(active, return_exceptions=True)
        return dict(result=state["messages"][-1][1])
    if name != "simulate":
        raise ValueError
    if state["busy"] or not state["live"]:
        return dict(error="Busy or camera offline. Do not retry.")
    state.update(busy=True, phase="Voice command")
    task = asyncio.current_task()
    try:
        async with asyncio.timeout(300):
            return await run_plan(args, spoken=True)
    except (Exception, asyncio.CancelledError) as exc:
        try:
            confirmed = (
                await asyncio.to_thread(identity) == launcher
                and (await arm.stop()).completed
            )
        except Exception:
            confirmed = False
        status = "Stop confirmed" if confirmed else "Stop unconfirmed"
        say("event", status)
        return dict(
            completed=False,
            status=status,
            cancelled=isinstance(exc, asyncio.CancelledError),
        )
    finally:
        state.update(busy=False, phase="Ready")


async def camera():
    async with RuaClient(URL) as view:
        while True:
            try:
                async with asyncio.timeout(3):
                    a = (await view.state()).arms[0]
                    frame = (await view.camera_jpeg("sim_overview")).jpeg
                    folder, objects = transfer.telemetry(launcher)
                    state["pillLocation"] = transfer.location(objects)
                    state["cupView"] = None
                    if transfer.inside(objects) and (folder / "cup.jpg").is_file():
                        state["cupView"] = base64.b64encode(
                            (folder / "cup.jpg").read_bytes()
                        ).decode()
                    state.update(
                        live=True, image=base64.b64encode(frame).decode(), **read(a)
                    )
            except Exception:
                state.update(live=False)
            await asyncio.sleep(0.08 if state["busy"] else 0.32)


async def route(path, body):
    global task
    if path == "/state":
        return json.dumps(state).encode()
    if path == "/stop":
        if state["busy"] and not task.cancelling():
            task.cancel()
    elif path == "/send":
        text = json.loads(body)["text"].strip()
        if not text or len(text) > 1200 or state["busy"] or not state["live"]:
            raise ValueError
        say("you", text)
        state.update(busy=True, phase="Sending to GPT")
        task = asyncio.create_task(chat(text))
    else:
        raise ValueError
    return b"{}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.headers.get("Host") != HOST:
            return self.send_error(403)
        html = self.path in ("/", "/voice.js", "/pcm.js")
        try:
            if self.command == "POST":
                if (
                    self.path not in ("/send", "/stop")
                    or self.headers.get("Origin") != "http://" + HOST
                    or self.headers.get("Content-Type") != "application/json"
                ):
                    raise ValueError
                size = int(self.headers["Content-Length"])
                if not 0 <= size <= 8192:
                    raise ValueError
                body = self.rfile.read(size)
            elif html or self.path == "/state":
                body = b""
            else:
                raise ValueError
            data = (
                (
                    HERE / ("index.html" if self.path == "/" else self.path[1:])
                ).read_bytes()
                if html
                else asyncio.run_coroutine_threadsafe(
                    route(self.path, body), loop
                ).result(5)
            )
        except Exception:
            return self.send_error(400)
        self.send_response(200)
        self.send_header(
            "Content-Type",
            "text/javascript"
            if self.path.endswith(".js")
            else "text/html; charset=utf-8"
            if html
            else "application/json",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET


async def main():
    global ai, client, arm, loop, launcher
    launcher = identity()
    path = ROOT / ".env"
    if path.is_symlink():
        raise ValueError
    key = dotenv_values(path, interpolate=False)["OPENAI_API_KEY"]
    loop = asyncio.get_running_loop()
    with ThreadingHTTPServer(("127.0.0.1", 18893), Handler) as server:
        async with (
            AsyncOpenAI(
                api_key=key,
                base_url="https://api.openai.com/v1",
                http_client=httpx.AsyncClient(trust_env=False),
                timeout=50,
                max_retries=0,
            ) as ai,
            RuaClient(URL) as client,
        ):
            await check()
            async with (
                client.session(record=False),
                voice.listener(sys.modules[__name__]),
            ):
                arm = client.arm("arm")
                a = await check()
                if (
                    a.mode.value == "disabled"
                    and not (await arm.enable(expected_revision=a.revision)).completed
                ):
                    raise RuntimeError
                await check()
                state.update(phase="Ready")
                threading.Thread(target=server.serve_forever, daemon=True).start()
                print("http://" + HOST, flush=True)
                await camera()


if __name__ == "__main__":
    asyncio.run(main())
