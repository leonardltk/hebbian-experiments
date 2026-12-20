import asyncio, base64, json, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import uuid, tempfile, os
import httpx2 as httpx
from dotenv import dotenv_values
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    JobMove,
    JobJointsGoal,
    JobGripper,
    JobRunCompleted,
)
from openai import AsyncOpenAI, APIError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "hackathon"))
import voice
import transfer
import learning
import coach
import flight
from connection import fresh_state, require_simulator

HOST = "127.0.0.1:18893"
PORT = "18895" if "--alternate-sim" in sys.argv else "18892"
URL = "http://127.0.0.1:" + PORT
MODEL = "gpt-6.3-astra"
import intent
import sweep
import secrets
import pan_review

SWEEP = "--sweep" in sys.argv
PROMPT, TOOL = (sweep.PROMPT, sweep.TOOL) if SWEEP else (intent.PROMPT, intent.TOOL)
ACTIONS = ["wave", "nod", "center", *intent.JOINTS, "grip", "observe"]
state = dict(messages=[], busy=False, phase="Connecting", live=False)
history = []
task = None


def say(role, text):
    state["messages"].append([role, text])
    state["messages"] = state["messages"][-80:]


def identity():
    return subprocess.check_output(
        [ROOT / "simulate.sh", "status", PORT], text=True, stderr=subprocess.DEVNULL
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
    if SWEEP:
        return sweep.world(state)
    _, s = transfer.telemetry(launcher)
    return dict(
        phase=state["phase"],
        live=state["live"],
        pill_location=transfer.location(s),
        objects=(
            {
                "cap": "purple shallow lid",
                "cup": "cup 1, nearby burgundy drinking vessel",
                "far_cup": "cup 2, teal target at y=20 cm",
                "pill": "brown capsule",
            }
            if s
            else {}
        ),
        positions_mm=(
            {
                name: [round(x * 1000, 1) for x in s[name]]
                for name in ("pill", "cup", "cap", "far_cup")
            }
            if s
            else {}
        ),
        joint_order=intent.JOINTS,
        degrees=state.get("degrees"),
        grip=state.get("grip"),
        recent_actions=recent[-8:],
        flick_training=state.get("training"),
        recent_simulation_replay=state.get("lastReplay"),
        cup2_shots=state.get("shots", []),
    )


async def practice(target, percent, speed, limit):
    attempts = []
    for i in range(1, limit + 1):
        if i > 1:
            state["phase"] = "Resetting for retry"
            await asyncio.sleep(1)
            await reset_scene(retrying=True)
        say("event", f"Attempt {i} of {limit} · {target.replace('far_cup', 'cup 2')}")
        result = await transfer.toss(sys.modules[__name__], target, percent, speed)
        state["shots"] = learning.summary(
            ROOT / ".local/arm-studio/arm-only-20cm-small.jsonl"
        )
        attempts.append(result.copy())
        if not result.get("completed") or result.get("target_hit"):
            break
        if target == "across":
            target = "cup" if attempts[0].get("destination") == "cup" else "cap"
        if target == "cap" or (target == "far_cup" and not result.get("tracked")):
            break
        if i < limit:
            say("event", "Miss recorded · adjusting next throw")
    return dict(result, attempts=attempts)


def sweep_phase():
    preview = state.get("preview")
    if not preview:
        return "Ready at rest"
    drop = (preview.get("trial") or {}).get("drop") or {}
    if not drop:
        return "Simulating"
    return "At B" if drop.get("at_b") else "Sweep stopped"


def finish_reset():
    global viewer_pose
    viewer_pose = None
    state.pop("preview", None)
    state.update(
        lane=0,
        radial=0,
        reach=0,
        cameraFit=None,
        runNumber=1,
        pillNumber=1,
        practiceStatus="",
        settings=flight.select("drop", state["settings"]["hz"]),
    )
    state["phase"] = "Ready at rest"
    say("event", "At rest · Two pills in cap · Teal cup empty")


def return_to_a():
    global trainer
    if viewer_pose is None:
        finish_reset()
        return
    if training_active():
        raise ValueError("Motion already active")
    state.update(phase="Returning to rest", practiceStatus="")
    trainer = asyncio.create_task(reset_viewer())


async def reset_viewer():
    try:
        seed = flight.select("drop", state["settings"]["hz"])
        if await train_flick(seed, reset_only=True):
            finish_reset()
        else:
            state["practiceStatus"] = "Paused"
    except asyncio.CancelledError:
        state.update(phase="Stopped", practiceStatus="Stopped")
        say("event", "Reset stopped")
        raise


async def run_plan(args, spoken=False):
    if SWEEP:
        try:
            request = sweep.validate(args, state["settings"])
        except ValueError as exc:
            return dict(completed=False, reason=str(exc), finished=[])
        if not spoken and args["ack"]:
            say("arm", args["ack"][:180])
        if request is None:
            return_to_a()
            return dict(
                completed=True,
                finished=[dict(operation="reset", status=state["phase"])],
            )
        start_training(request, practice=args["action"] == "practice")
        return dict(
            completed=True,
            finished=[
                dict(operation=args["action"], status="Sweep started, outcome pending.")
            ],
        )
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
            if op in ("train", "trial"):
                start_training(
                    flight.select(t, v or flight.DEFAULT_HZ) if op == "trial" else None
                )
                return dict(
                    completed=True,
                    finished=[
                        dict(
                            operation=op,
                            status="Simulation requested. Watch the separate replay panel for measured results.",
                        )
                    ],
                )
            if op in ("hold", "place"):
                result = await transfer.transfer(
                    sys.modules[__name__], "", "gripper" if op == "hold" else t
                )
            elif op == "practice":
                state["phase"] = "Resetting for Cup 2 practice"
                if not await reset_scene(retrying=True):
                    raise RuntimeError("Practice reset unconfirmed")
                result = await practice(t, 0, speed, v or 3)
            elif op == "toss":
                result = await practice(
                    t,
                    v,
                    speed,
                    1 if v or t == "cap" or (t == "across" and start != "cap") else 3,
                )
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
        if op in ("practice", "toss"):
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
    result = {}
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
        if isinstance(e, (APIError, TimeoutError)) and result.get("completed"):
            # The robot already finished. Never stop or replay it for a reporting failure.
            last = result["finished"][-1]
            if last["operation"] in ("practice", "toss"):
                landing = {"far_cup": "cup 2", "cup": "cup 1", "cap": "the cap"}.get(
                    last["landing"]
                )
                report = (
                    f"Pill landed in {landing}." if landing else "Landing unconfirmed."
                )
                report += " Use Reset Scene to try again."
            else:
                report = "Command completed. GPT’s follow-up was unavailable."
            say("event", report)
            history = (
                history
                + [
                    dict(role="user", content=text),
                    dict(role="assistant", content=report),
                ]
            )[-20:]
            return
        if SWEEP:
            say(
                "event",
                (
                    "Command cancelled"
                    if isinstance(e, asyncio.CancelledError)
                    else "Chat unavailable. Run drop works locally."
                ),
            )
            return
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
        state.update(
            busy=False,
            phase=(sweep_phase() if SWEEP else "Ready"),
        )


async def voice_action(name, args):
    global task
    if name == "status":
        return world()
    if name == "stop":
        if not state["busy"] and not training_active():
            return dict(idle=True)
        active = trainer if training_active() else task
        await route("/stop", b"")
        await asyncio.gather(active, return_exceptions=True)
        return dict(result=state["messages"][-1][1])
    if name != "simulate":
        raise ValueError
    if training_active() or state["busy"] or not state["live"]:
        return dict(error="Busy or camera offline. Do not retry.")
    if not SWEEP:
        state.pop("preview", None)
    state.update(busy=True, phase="Voice command")
    task = asyncio.current_task()
    try:
        async with asyncio.timeout(300):
            return await run_plan(args, spoken=True)
    except (Exception, asyncio.CancelledError) as exc:
        if SWEEP:
            return dict(
                completed=False,
                cancelled=isinstance(exc, asyncio.CancelledError),
                status="Voice command interrupted.",
            )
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
        state.update(
            busy=False,
            phase=(sweep_phase() if SWEEP else "Ready"),
        )


trainer = None


def training_active():
    return trainer is not None and not trainer.done()


# The only inputs to pan_review.choose are camera recordings with synchronized
# encoders. Keep the simulator verification report in a separate object.
reference = None
clips = {}
clip_id = 0
# Carry the final simulated scene into the next pickup.
viewer_pose = None


def describe_lane(offset):
    if not state.get("radial"):
        return "Center"
    return f"{offset:+}° · {state['radial']} mm outside"


def remember(rec, hit):
    global clip_id
    clip_id += 1
    clips[clip_id] = rec
    state.setdefault("clips", []).append(
        dict(
            id=clip_id,
            n=rec["n"],
            hit=hit,
            hz=rec["hz"],
            pct=rec["trigger_pct"],
            reach=rec["reach"],
            lane=describe_lane(state["lane"]),
        )
    )
    while len(clips) > pan_review.MAX_HISTORY + 1:
        clips.pop(next(iter(clips)))
        state["clips"].pop(0)


async def camera_attempt(n, trial, offset, *, second=False):
    state.update(
        trial=trial,
        settings=trial,
        reach=trial.get("reach", 0),
        cameraFit=None,
        lane=offset,
        runNumber=n,
        phase="Simulating",
        pillNumber=2 if second else 1,
    )
    frames = []
    prefix = []
    measured = await train_flick(
        trial, offset=offset, capture=frames, pickup=prefix, second=second
    )
    if not measured:
        raise pan_review.ReviewError(
            "The controller did not return a completed recording."
        )
    rec = pan_review.record(n, trial["hz"], trial["trigger_pct"], frames)
    rec.update(pickup=prefix, fit=state["cameraFit"], reach=state["reach"])
    remember(rec, measured["hit"])
    return rec, measured


async def camera_session(trial, practice):
    global reference
    hz = trial["hz"]
    seed = flight.select("drop", hz)
    try:
        if not practice:
            offset = state["lane"]
            if state.get("radial"):
                trial = dict(trial, reach=state["reach"])
            n = state.get("runNumber", 0) + 1 if state["radial"] else 1
            rec, report = await camera_attempt(n, trial, offset)
            if not state["radial"] and trial == seed and report["hit"]:
                reference = dict(rec, reference=True)
            return
        baseline = [reference] if reference and reference["hz"] == hz else []
        offset = secrets.randbelow(45) - 22
        state["radial"] = 18 + secrets.randbelow(23)
        say(
            "event",
            f"New cup · {describe_lane(offset)} · Starting at {seed['trigger_pct']:g}%",
        )
        recent = []
        next_trial = seed
        for attempt in range(1, pan_review.MAX_ATTEMPTS + 1):
            n = attempt + len(baseline)
            second = attempt % 2 == 0
            if attempt > 1:
                say(
                    "event",
                    "Picking up the remaining pill"
                    if second
                    else "Two misses · Refilling the cap with two pills",
                )
            rec, report = await camera_attempt(n, next_trial, offset, second=second)
            if report["hit"]:
                state["practiceStatus"] = f"Hit on run {n} · Training complete"
                say(
                    "arm",
                    f"Run {n} landed in the cup. Training stopped at the first verified hit.",
                )
                return
            if (
                not report["drop"].get("at_b")
                or not report["drop"].get("release_ms")
                or rec["opening_index"] is None
            ):
                raise pan_review.ReviewError(
                    "No completed drop to review. Check the controller report."
                )
            if attempt == pan_review.MAX_ATTEMPTS:
                raise pan_review.ReviewError(
                    "Practice limit reached. The last drop missed."
                )
            if not rec["fit"]:
                raise pan_review.ReviewError(
                    "Cup rim not visible. No reach change applied."
                )
            recent.append(rec)
            window = baseline + recent[-(pan_review.MAX_HISTORY - len(baseline)) :]
            state.update(
                phase="GPT reviewing",
                reviewing=True,
                practiceStatus=f"Run {n} missed · Reviewing {len(rec['selected'])} frames and encoders",
            )
            say(
                "event",
                f"Run {n} missed · GPT is reviewing the right camera and joint readings",
            )
            try:
                advice = await pan_review.choose(ai, MODEL, window)
            finally:
                state["reviewing"] = False
            state["clips"][-1]["advice"] = advice
            next_trial = flight.select("drop", hz, advice["trigger_pct"])
            next_trial["reach"] = advice["reach"]
            adjustment = f"Reach {rec['reach']} → {advice['reach']} mm · {advice['direction'].title()} · {rec['trigger_pct']:g}% → {advice['trigger_pct']:g}%"
            state["practiceStatus"] = adjustment
            say(
                "arm",
                f"GPT review · {adjustment}\n{advice['observation']}\n{advice['signals']}\n{advice['prediction']}",
            )
    except asyncio.CancelledError:
        state["practiceStatus"] = "Stopped"
        say("event", "Stopped · No further drop is scheduled")
        raise
    except pan_review.ReviewError as exc:
        state["practiceStatus"] = "Paused"
        say("event", f"Paused · {exc}")
    except Exception as exc:
        print(
            "Camera review interrupted",
            type(exc).__name__,
            getattr(exc, "status_code", None),
            flush=True,
        )
        state["practiceStatus"] = "Paused"
        say("event", "Review unavailable. Paused without guessing a new release.")
    finally:
        state.update(trial=None, reviewing=False, practicing=False, phase=sweep_phase())
        if not state.get("preview"):
            state.update(
                lane=0, radial=0, reach=0, cameraFit=None, runNumber=1, settings=seed
            )


def start_training(trial=None, *, practice=False):
    global trainer
    if training_active():
        raise ValueError("Training already active")
    if SWEEP:
        if not trial or trial["mode"] != "drop" or station.returncode is not None:
            raise ValueError("Only the pan drop is available in this scene")
        state.update(practicing=practice, practiceStatus="", reviewing=False)
        trainer = asyncio.create_task(camera_session(trial, practice))
        return
    state.update(reviewed=0, trial=trial)
    trainer = asyncio.create_task(train_flick(trial))


async def train_flick(
    trial, *, offset=0, capture=None, reset_only=False, pickup=None, second=False
):
    global viewer_pose
    measured = None
    proc = None
    keep_preview = False
    if reset_only:
        say("event", "Returning to rest · Centering cup")
    elif SWEEP:
        say(
            "event",
            f"Run {state['runNumber']} · {describe_lane(offset)} · {trial['hz']} Hz · Open at {trial['trigger_pct']:g}%",
        )
    elif trial:
        say(
            "event",
            f"{trial['label']} · Native RUA at {trial['hz']} Hz · 2.5 rad/s limit · Simulating from rest",
        )
    else:
        say("event", "Cup 2 · RUA 50 Hz · learning rest tilt and wrist-only release")
    if not SWEEP:
        state.pop("preview", None)
    state.pop("training", None)
    try:
        if SWEEP:
            folder = sweep_folder
            checkpoint = folder / "unused.json"
        else:
            await check()
            folder, objects = transfer.telemetry(launcher)
            if not transfer.far_ready(objects):
                raise RuntimeError("No verified tabletop")
            checkpoint = ROOT / ".local/arm-studio/cup2-20cm-small/run.json"
        options = ["--trial", trial["mode"], str(trial["hz"])] if trial else []
        if trial and trial["mode"] == "drop":
            options.append(str(trial["trigger_pct"]))
            if SWEEP:
                options.extend(
                    [
                        str(offset),
                        str(0 if reset_only else state["radial"]),
                        str(trial.get("reach", 0)),
                    ]
                )
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="flick-", dir="/private/tmp"
        ) as scratch:
            if SWEEP and viewer_pose is not None:
                (Path(scratch) / "viewer.json").write_text(
                    json.dumps(
                        dict(pose=viewer_pose, reset_only=reset_only, second=second)
                    )
                )
            proc = await asyncio.create_subprocess_exec(
                ROOT / "rua/.venv/bin/python",
                "-B",
                HERE / "flick.py",
                folder / "run",
                checkpoint,
                *options,
                stdin=asyncio.subprocess.PIPE,
                cwd=scratch,
                start_new_session=True,
                stdout=asyncio.subprocess.PIPE,
                limit=2**20,
                env={
                    k: os.environ[k]
                    for k in ("PATH", "HOME", "TMPDIR", "LANG")
                    if k in os.environ
                },
            )
            pending_review = None
            pending_packet = None
            try:
                while line := await proc.stdout.readline():
                    update = json.loads(line)
                    if "review_during_replay" in update:
                        if pending_review is not None:
                            raise RuntimeError("Duplicate review request")
                        pending_packet = update["review_during_replay"]
                        state["reviewing"] = True
                        pending_review = asyncio.create_task(
                            coach.propose(
                                ai, MODEL, pending_packet, checkpoint.parent / "frames"
                            )
                        )
                    elif "consult" in update:
                        packet = update["consult"]
                        state["reviewing"] = True
                        try:
                            if pending_review is not None:
                                if pending_packet != packet:
                                    raise RuntimeError("Review evidence changed")
                                choice = await pending_review
                                pending_review = pending_packet = None
                            else:
                                choice = await coach.propose(
                                    ai, MODEL, packet, checkpoint.parent / "frames"
                                )
                        except coach.NoEvidence:
                            say(
                                "event",
                                "Review paused. No usable video or signals remain.",
                            )
                            return
                        except Exception as exc:
                            print(
                                "Coach unavailable",
                                type(exc).__name__,
                                getattr(exc, "status_code", None),
                                flush=True,
                            )
                            say(
                                "event",
                                "GPT review unavailable or invalid. Training paused before the next throw. Resume to retry.",
                            )
                            return
                        finally:
                            state["reviewing"] = False
                        trials = choice["trials"]
                        state["reviewed"] = choice["video_count"]
                        title = (
                            f"GPT · #{trials[0]}–{trials[-1]}"
                            if trials
                            else "GPT · first throw from rest"
                        )
                        if choice["missing"]:
                            say(
                                "event", "Unavailable · " + ", ".join(choice["missing"])
                            )
                        motion = choice["motion"]
                        timing = f"open at {motion['release_fraction']:.0%}"
                        say(
                            "arm",
                            title
                            + f" · Rest tilt {choice['motion']['rest_tilt_deg']:g}° · wrist only · {timing}\n{choice['observation']}\n\nHypothesis · {choice['hypothesis']}\nNext · {choice['change']}\nPrediction · {choice['prediction']}",
                        )
                        proc.stdin.write(
                            (json.dumps(choice, allow_nan=False) + "\n").encode()
                        )
                        await proc.stdin.drain()
                    elif "rejection" in update:
                        count = update["revision"]
                        suffix = (
                            f" · requesting revision {count + 1}/3" if count < 3 else ""
                        )
                        say(
                            "event",
                            "Rejected before movement"
                            + suffix
                            + " · "
                            + update["rejection"][:250],
                        )
                    elif "paused" in update:
                        say("event", update["paused"])
                    elif "adjustment" in update:
                        say("event", update["adjustment"])
                    elif "progress" in update:
                        stats = update["progress"]
                        state["training"] = stats
                        if stats["hits"]:
                            say(
                                "arm",
                                f"Hit on attempt {stats['bestN']} · training stopped. Replaying the saved motion.",
                            )
                    elif SWEEP and "camera_fit" in update:
                        fit = update["camera_fit"]
                        state["cameraFit"] = fit
                        if fit and state["radial"]:
                            say(
                                "event",
                                f"Camera · Cup {fit['outside_mm']} mm outside original arc at {fit['pan_deg']:+}° · Reach +{state['reach']} mm",
                            )
                    elif "frame" in update:
                        if SWEEP:
                            viewer_pose = update.pop("viewer_pose", None)
                        if pickup is not None and update.get("loading_sensor"):
                            pickup.append(
                                dict(
                                    frame=update["frame"],
                                    sensor=update["loading_sensor"],
                                    stage=update["stage"],
                                )
                            )
                            if update["stage"] == "Lift from cap" and (
                                len(pickup) == 1
                                or pickup[-2]["stage"] != update["stage"]
                            ):
                                say(
                                    "event",
                                    "Both jaws in contact · Lifting pill from cap",
                                )
                        state["preview"] = update
                        if capture is not None and update.get("sensor") is not None:
                            capture.append(
                                dict(frame=update["frame"], sensor=update["sensor"])
                            )
                    elif "overhead" in update:
                        state["preview"]["overhead"] = update["overhead"]
                    elif "replay" in update:
                        result = update["replay"]
                        label = (
                            "settled in Cup 2"
                            if result["hit"]
                            else f"{result['mm']:.1f} mm from centre"
                        )
                        label += f" · rise {result['rise']:.2f} mm · vᶻ {result['vz']:+.2f} m/s · toward cup {result['forward']:+.2f} m/s"
                        if result.get("joint_velocity"):
                            label += f" · wrist at separation {result['joint_velocity'][3]:.2f} rad/s"
                        label += f" · peak {result['wrist_peak_rad_s']:.2f} rad/s"
                        _, downrange, up = result["hand_velocity_peak"]
                        label += f" · hand at peak {downrange:+.3f} forward, {up:+.3f} vertical m/s"
                        if result["grip_minus_peak_ms"] is not None:
                            label += f" · grip loss {result['grip_minus_peak_ms']:+d} ms from peak"
                        if result.get("arm_recontact"):
                            label += " · hand recontact"
                        if result["clear_s"] is None:
                            label += " · still on arm"
                        if trial:
                            measured = flight.summary(trial, result)
                            state["lastReplay"] = measured
                            state["preview"]["result"] = measured["headline"]
                            state["preview"]["trial"] = measured
                            keep_preview = True
                            if SWEEP:
                                say(
                                    "event",
                                    measured["headline"]
                                    + (" · Verified" if measured["hit"] else ""),
                                )
                            else:
                                say("event", measured["details"])
                            continue
                        if result["verification"]:
                            label += (
                                " · review files saved"
                                if result["hit"]
                                else " · export withheld"
                            )
                        title = f"Replay #{result['n']}"
                        say("event", f"{title} · {label}")
                        state["preview"]["result"] = label
                if await proc.wait() != 0:
                    raise RuntimeError("Worker failed")
                if reset_only:
                    return True
            finally:
                state["reviewing"] = False
                if pending_review is not None:
                    pending_review.cancel()
                    await asyncio.gather(pending_review, return_exceptions=True)
                if proc.returncode is None:
                    try:
                        os.killpg(proc.pid, 15)
                    except ProcessLookupError:
                        pass
                    await proc.communicate()
    except asyncio.CancelledError:
        if SWEEP:
            raise
        say(
            "event",
            "Trial stopped" if trial else "Training stopped · completed attempts saved",
        )
    except Exception as error:
        print("Training unavailable", type(error).__name__, flush=True)
        say("event", "Training interrupted. Check simulator and training worker.")
    finally:
        state["trial"] = None
        if SWEEP:
            state["phase"] = sweep_phase() if keep_preview else "Stopped"
        if not SWEEP and not keep_preview:
            state.pop("preview", None)
    return measured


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
                    if (
                        state["pillLocation"] in ("cup", "far_cup")
                        and (folder / "cup.jpg").is_file()
                    ):
                        state["cupView"] = base64.b64encode(
                            (folder / "cup.jpg").read_bytes()
                        ).decode()
                    state.update(
                        live=True, image=base64.b64encode(frame).decode(), **read(a)
                    )
            except Exception:
                state.update(live=False)
            await asyncio.sleep(0.08 if state["busy"] else 0.32)


async def reset_scene(retrying=False):
    request = None
    try:
        async with asyncio.timeout(20):
            a = await check()
            folder, objects = transfer.telemetry(launcher)
            if not objects or "reset_id" not in objects:
                raise RuntimeError("Tabletop reset unavailable")
            move = JobMove(
                goal=JobJointsGoal(joints=transfer.HOME),
                gripper_opening=0.0,
                max_joint_speed=1.45,
            )
            result = await arm.run_job(
                [move], expected_revision=a.revision, purpose="Reset scene"
            )
            if not isinstance(result.phase, JobRunCompleted):
                raise RuntimeError("Home motion interrupted")
            a = await check()
            if (
                max(abs(x - y) for x, y in zip(a.measured_joints, transfer.HOME)) > 0.04
                or abs(a.gripper_opening) > 0.04
            ):
                raise RuntimeError("Home pose unconfirmed")
            state["phase"] = "Restoring objects"
            token = uuid.uuid4().hex
            request = folder / "reset.request"
            tmp = folder / "reset.tmp"
            tmp.write_text(token)
            tmp.replace(request)
            async with asyncio.timeout(4):
                while True:
                    await asyncio.sleep(0.1)
                    _, s = transfer.telemetry(launcher)
                    if (
                        s
                        and s.get("reset_id") == token
                        and transfer.in_cap(s)
                        and transfer.aligned(s)
                        and transfer.cup_ready(s)
                        and transfer.far_ready(s)
                    ):
                        break
            if not retrying:
                recent.clear()
                history.clear()
            state.update(cupView=None, pillLocation="cap", **read(a))
            say("event", "Scene reset · arm home, pill in cap, both cups empty")
            return True
    except (Exception, asyncio.CancelledError) as error:
        if retrying:
            raise
        try:
            stopped = (
                await asyncio.to_thread(identity) == launcher
                and (await arm.stop()).completed
            )
        except Exception:
            stopped = False
        reason = (
            "Reset cancelled"
            if isinstance(error, asyncio.CancelledError)
            else "Reset unconfirmed"
        )
        say(
            "event",
            reason + (" · stop confirmed" if stopped else " · stop unconfirmed"),
        )
    finally:
        if request:
            request.unlink(missing_ok=True)
        if not retrying:
            state.update(busy=False, phase="Ready")


async def route(path, body):
    global task
    if path == "/state":
        return json.dumps(
            dict(
                state,
                busy=state["busy"] or training_active(),
                trainingActive=training_active(),
                flightModes={
                    k: m.label
                    for k, m in flight.MODES.items()
                    if not SWEEP or k == "drop"
                },
                frequencies=flight.RATES,
                defaultRate=flight.DEFAULT_HZ,
                dropSetup=dict(
                    a=flight.PAN_A,
                    b=flight.PAN_B,
                    limits=flight.DROP_RANGE,
                    trigger=flight.DEFAULT_TRIGGER,
                    triggers=flight.DROP_TRIGGERS,
                    midpoint=flight.PAN_MID,
                ),
            )
        ).encode()
    if SWEEP and path.startswith("/recording/"):
        key = path.removeprefix("/recording/")
        if not key.isdecimal() or int(key) not in clips:
            raise ValueError("Recording unavailable")
        return json.dumps(clips[int(key)]).encode()
    if SWEEP and path == "/practice":
        if state["busy"] or not state["live"] or training_active():
            raise ValueError("Arm unavailable")
        request = json.loads(body)
        if not isinstance(request, dict) or set(request) != {"hz"}:
            raise ValueError("Select a rate")
        start_training(flight.select("drop", request["hz"]), practice=True)
    elif path in ("/train", "/trial"):
        if state["busy"] or not state["live"] or training_active():
            raise ValueError
        if SWEEP and path != "/trial":
            raise ValueError("Use a single pan sweep")
        if path == "/trial":
            request = json.loads(body)
            if not isinstance(request, dict) or set(request) not in (
                {"mode", "hz"},
                {"mode", "hz", "trigger_pct"},
            ):
                raise ValueError("Expected a motion, rate and optional pan trigger")
            start_training(flight.select(**request))
        else:
            start_training()
    elif path == "/live":
        if training_active():
            raise ValueError
        if SWEEP:
            return_to_a()
        else:
            state.pop("preview", None)
    elif path == "/stop":
        if training_active() and not trainer.cancelling():
            trainer.cancel()
        if state["busy"] and not task.cancelling():
            task.cancel()
    elif path == "/reset":
        if training_active() or state["busy"] or not state["live"]:
            raise ValueError
        if SWEEP:
            return_to_a()
            return b"{}"
        state.pop("preview", None)
        state.update(busy=True, phase="Returning home")
        task = asyncio.create_task(reset_scene())
    elif path == "/send":
        text = json.loads(body)["text"].strip()
        if (
            not text
            or len(text) > 1200
            or training_active()
            or state["busy"]
            or not state["live"]
        ):
            raise ValueError
        if not SWEEP:
            state.pop("preview", None)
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
                    self.path
                    not in (
                        "/send",
                        "/stop",
                        "/reset",
                        "/train",
                        "/trial",
                        "/practice",
                        "/live",
                    )
                    or self.headers.get("Origin") != "http://" + HOST
                    or self.headers.get("Content-Type") != "application/json"
                ):
                    raise ValueError
                size = int(self.headers["Content-Length"])
                if not 0 <= size <= 8192:
                    raise ValueError
                body = self.rfile.read(size)
            elif (
                html
                or self.path == "/state"
                or (SWEEP and self.path.startswith("/recording/"))
            ):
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
            (
                "text/javascript"
                if self.path.endswith(".js")
                else "text/html; charset=utf-8"
                if html
                else "application/json"
            ),
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET


async def main():
    global ai, client, arm, loop, launcher, station, sweep_folder
    if not SWEEP:
        launcher = identity()
        state["shots"] = learning.summary(
            ROOT / ".local/arm-studio/arm-only-20cm-small.jsonl"
        )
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
        ):
            if SWEEP:
                async with (
                    sweep.ready() as (station, sweep_folder, ready),
                    voice.listener(sys.modules[__name__]),
                ):
                    state.update(
                        **ready,
                        live=True,
                        phase="Ready at rest",
                        pillLocation="cap",
                        lane=0,
                        radial=0,
                        reach=0,
                        cameraFit=None,
                        runNumber=1,
                        clips=[],
                        practiceStatus="",
                        practicing=False,
                        settings=flight.select("drop", flight.DEFAULT_HZ),
                    )
                    threading.Thread(target=server.serve_forever, daemon=True).start()
                    print("http://" + HOST + " · Pan sweep · MuJoCo only", flush=True)
                    await station.wait()
                    raise RuntimeError("The isolated simulator stopped")
            async with RuaClient(URL) as client:
                await serve_tabletop(server)


async def serve_tabletop(server):
    global arm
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
