"""Calibrated SO-101 waypoints for the tabletop fixture only."""

import asyncio, json, math, time
from pathlib import Path
from hebbian_rua.client.contract.server_api import (
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
)

# Angles in radians. The pad centre is 14 mm beyond the tool frame.
HIGH = [0.42780, -0.46971, 0.02092, 1.39879, -0.68953]
LOW = [0.42780, 0.08067, -0.10272, 1.44205, -0.68953]
ALIGN = [0.42780, 0.34007, -0.27486, 1.50479, -0.68953]
REACH = [0.42780, 0.35805, -0.15706, 1.36901, -0.68953]
CARRY = [-0.201, -0.57465, 0.10097, 1.42368, -1.31833]
HOME = [0.0, -0.82, 0.32, 0.46, 0.0]
STEPS = [
    ("Centre", HOME),
    ("Open jaws", 0.09),
    ("Approach", HIGH),
    ("Lower", LOW),
    ("Align", ALIGN),
    ("Reach", REACH),
    ("Pinch", 0.0),
    ("Lift", ALIGN),
    ("Raise", LOW),
    ("Clear rim", HIGH),
    ("Carry", CARRY),
    ("Release", 0.14),
    ("Retract", HIGH),
    ("Return", HOME),
]


def telemetry(launcher):
    pid = int(launcher.split("(launcher ")[1].split(")")[0])
    for path in Path("/tmp").glob("so101-*/objects.json"):
        try:
            s = json.loads(path.read_text())
            if s["launcher"] == pid and 0 <= time.monotonic() - s["stamp"] < 0.6:
                return path.parent, s
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return None, None


def inside(s):
    return bool(
        s
        and s["cup_contact"]
        and not s["held"]
        and s["upright"] > 0.98
        and math.dist(s["pill"][:2], s["cup"][:2]) < 0.026
        and 0.005 < s["pill"][2] - s["cup"][2] < 0.022
    )


def aligned(s):
    return (
        math.dist(s["pill"], [0.247, -0.092, 0.0084]) < 0.0012
        and math.dist(s["cap"], [0.245, -0.094, 0]) < 0.003
        and abs(s["axis"][0] * 0.919145 + s["axis"][1] * 0.393919) > 0.995
    )


def cup_ready(s):
    return s["upright"] > 0.99 and math.dist(s["cup"], [0.251, 0.044, 0]) < 0.005


async def transfer(app, ack):
    def fail(reason):
        app.say("event", reason)
        return dict(completed=False, reason=reason)

    _, s = telemetry(app.launcher)
    if not s:
        return fail("Tabletop measurements unavailable")
    if inside(s):
        app.say("event", "Pill already in cup")
        return dict(completed=True, already_in_cup=True)
    if not aligned(s) or not cup_ready(s):
        return fail("Objects outside calibrated pickup positions")
    if ack:
        app.say("arm", ack[:180])
    peak = 0
    for stage, target in STEPS:
        app.state["phase"] = "Pill · " + stage
        a = await app.check()
        if isinstance(target, float):
            step = JobGripper(gripper_opening=target)
        else:
            step = JobMove(goal=JobJointsGoal(joints=target), max_joint_speed=0.65)
        result = await app.arm.run_job(
            [step], purpose="Pill " + stage, expected_revision=a.revision
        )
        if not isinstance(result.phase, JobRunCompleted):
            return fail(stage + " interrupted: " + result.phase.state)
        await asyncio.sleep(0.38 if stage == "Release" else 0.14)
        _, s = telemetry(app.launcher)
        if not s:
            return fail("Lost tabletop measurements")
        if not cup_ready(s):
            return fail("Cup moved outside the transfer area")
        if stage == "Align" and not aligned(s):
            return fail("Pill shifted before pickup")
        if stage in ("Lift", "Raise", "Clear rim", "Carry"):
            if not s["held"] or s["pill"][2] < 0.02:
                return fail(stage + " · grasp unconfirmed")
            peak = max(peak, s["pill"][2])
            if stage == "Lift":
                app.say("event", "Pill lifted · contact on both jaws")
        if stage == "Carry":
            if math.dist(s["pill"][:2], s["cup"][:2]) > 0.018 or s["pill"][2] < 0.12:
                return fail("Release blocked · pill off target")
            app.say("event", "Pill above cup · releasing")
        if stage in ("Release", "Retract", "Return") and not inside(s):
            return fail("Pill not confirmed inside cup")
    app.say("event", "Pill settled inside cup · verified")
    return dict(
        completed=True,
        inside_cup=True,
        lift_height_mm=round(peak * 1000),
        final_height_mm=round(s["pill"][2] * 1000),
    )
