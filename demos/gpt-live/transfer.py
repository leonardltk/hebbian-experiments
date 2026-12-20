"""Calibrated SO-101 waypoints for the tabletop fixture only."""

import asyncio, json, math, time
import learning
import flight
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


def inside_far(s):
    return bool(
        s
        and s.get("far_contact")
        and not s["held"]
        and s["far_upright"] > 0.98
        and flight.inside_cup2(
            math.dist(s["pill"][:2], s["far_cup"][:2]), s["pill"][2] - s["far_cup"][2]
        )
    )


def far_ready(s):
    return bool(
        s
        and s.get("far_upright", 0) > 0.99
        and math.dist(s["far_cup"], [*flight.CUP_XY, 0]) < 0.015
    )


def aligned(s):
    return (
        min(
            math.dist(s["pill"], expected)
            for expected in ([0.247, -0.092, 0.0084], [0.24667, -0.09669, 0.0084])
        )
        < 0.0012
        and math.dist(s["cap"], [0.245, -0.094, 0]) < 0.003
        and abs(s["axis"][0] * 0.919145 + s["axis"][1] * 0.393919) > 0.995
    )


def cup_ready(s):
    return s["upright"] > 0.99 and math.dist(s["cup"], [0.251, 0.044, 0]) < 0.005


# Inverse kinematics at the measured cup pickup, with the wrist tilted
# to keep the broad jaw housings clear of the tapered cup wall.
CUP_HIGH = [-0.195385, -0.468737, 0.016144, 1.402593, 0.109285]
CUP_LOW = [-0.195384, 0.031074, -0.034949, 1.393875, 0.109286]
CUP_ALIGN = [-0.195384, 0.152518, -0.003768, 1.31125, 0.109286]
CUP_REACH = [-0.195384, 0.167204, 0.121194, 1.161602, 0.109286]
CAP_HIGH = [0.432087, -0.492104, 0.038168, 1.403937, -0.685243]
CAP_LOW = [0.432088, 0.054366, -0.069488, 1.435122, -0.685242]
CAP_PLACE = [0.432088, 0.324905, -0.140981, 1.386076, -0.685242]


def in_cap(s):
    return bool(
        s
        and not s["held"]
        and not s["cup_contact"]
        and math.dist(s["pill"][:2], s["cap"][:2]) < 0.019
        and 0.007 < s["pill"][2] - s["cap"][2] < 0.010
    )


def location(s):
    if not s:
        return "unknown"
    if s["held"]:
        return "gripper"
    if inside_far(s):
        return "far_cup"
    if inside(s):
        return "cup"
    if in_cap(s):
        return "cap"
    return "unconfirmed"


def backwards(s):
    x, y, _ = s["pill"]
    theta = math.atan2(s["axis"][1], s["axis"][0])
    # The second set approaches a pill lying across the cup after a round trip.
    if math.dist((x, y), (0.2578, 0.0393)) < 0.002:
        ref_x, ref_y, angle = 0.2578, 0.0393, 0.351
        high = [-0.18247, -0.53416, 0.07279, 1.41137, -1.3538]
        low = [-0.18247, -0.04203, 0.05503, 1.377, -1.3538]
        align = [-0.18247, 0.08068, 0.09126, 1.28806, -1.3538]
        reach = [-0.18247, 0.18822, 0.0861, 1.23567, -1.3538]
    elif math.dist((x, y), (0.2624, 0.045)) < 0.002:
        ref_x, ref_y, angle = 0.2624, 0.045, -1.3145
        high, low, align, reach = CUP_HIGH, CUP_LOW, CUP_ALIGN, CUP_REACH
    else:
        return None
    yaw = math.remainder(theta - angle, math.pi)
    if abs(yaw) > 0.12:
        return None
    pan = math.atan2(ref_y, ref_x - 0.03884) - math.atan2(y, x - 0.03884)

    def correct(q):
        return [q[0] + pan, *q[1:4], q[4] + pan + yaw]

    return [
        ("Centre", HOME),
        ("Open jaws", 0.05),
        ("Approach", correct(high)),
        ("Lower", correct(low)),
        ("Align", correct(align)),
        ("Reach", correct(reach)),
        ("Pinch", 0.0),
        ("Lift", correct(align)),
        ("Raise", correct(low)),
        ("Clear rim", correct(high)),
        ("Carry", CAP_HIGH),
        ("Lower to cap", CAP_LOW),
        ("Place", CAP_PLACE),
        ("Release", 0.07),
        ("Withdraw", CAP_LOW),
        ("Retract", CAP_HIGH),
        ("Return", HOME),
    ]


def place_steps(destination):
    if destination == "cup":
        return STEPS[
            next(i for i, (label, _) in enumerate(STEPS) if label == "Carry") :
        ]
    return [
        ("Carry", CAP_HIGH),
        ("Lower to cap", CAP_LOW),
        ("Place", CAP_PLACE),
        ("Release", 0.07),
        ("Withdraw", CAP_LOW),
        ("Retract", CAP_HIGH),
        ("Return", HOME),
    ]


async def transfer(app, ack, destination="cup"):
    def fail(reason):
        app.say("event", reason)
        return dict(completed=False, reason=reason)

    _, s = telemetry(app.launcher)
    if not s:
        return fail("Tabletop measurements unavailable")
    source = location(s)
    if destination not in ("cup", "cap", "gripper"):
        raise ValueError
    if source == destination:
        app.say("event", f"Pill already in {destination}")
        return dict(completed=True, already_at=destination)
    if (
        source not in ("cup", "cap", "gripper")
        or not cup_ready(s)
        or math.dist(s["cap"], [0.245, -0.094, 0]) > 0.003
    ):
        return fail("Objects outside calibrated pickup positions")
    if source == "gripper":
        if s["pill"][2] < 0.12:
            return fail("Held pill below safe carry height")
        steps = place_steps(destination)
    else:
        steps = backwards(s) if source == "cup" else STEPS if aligned(s) else None
        if steps and destination == "gripper":
            steps = steps[
                : next(i for i, (label, _) in enumerate(steps) if label == "Carry")
            ]
    if not steps:
        return fail("Pill outside calibrated pickup pose")
    initial = s["pill"]
    if ack:
        app.say("arm", ack[:180])
    peak = 0
    pan_offset = 0
    for stage, target in steps:
        app.state["phase"] = "Pill · " + stage
        a = await app.check()
        if stage == "Carry":
            # Re-aim the calibrated wrist path from the current target bearing.
            # Maintain wrist yaw while the base rotates.
            nominal = [0.251, 0.044] if destination == "cup" else [0.245, -0.094]
            pan_offset = learning.polar(nominal)[0] - learning.polar(s[destination])[0]
        if stage in ("Carry", "Lower to cap", "Place", "Withdraw"):
            target = list(target)
            target[0] += pan_offset
            target[4] += pan_offset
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
        if stage == "Align" and math.dist(initial, s["pill"]) > 0.0015:
            return fail("Pill shifted before pickup")
        if stage in ("Lift", "Raise", "Clear rim", "Carry", "Lower to cap"):
            if not s["held"] or s["pill"][2] < 0.02:
                return fail(stage + " · grasp unconfirmed")
            peak = max(peak, s["pill"][2])
            if stage == "Lift":
                app.say("event", "Pill lifted · contact on both jaws")
        if stage == "Carry":
            if (
                math.dist(s["pill"][:2], s[destination][:2]) > 0.018
                or s["pill"][2] < 0.12
            ):
                return fail("Release blocked · pill off target")
            app.say("event", f"Pill above {destination}")
        if stage == "Place" and (
            not s["held"] or math.dist(s["pill"][:2], s["cap"][:2]) > 0.012
        ):
            return fail("Release blocked · grasp or placement unconfirmed")
        if (
            stage in ("Release", "Withdraw", "Retract", "Return")
            and location(s) != destination
        ):
            return fail(f"Pill not confirmed inside {destination}")
    if destination == "gripper":
        if not s["held"] or s["pill"][2] < 0.12:
            return fail("Hold unconfirmed")
        app.say("event", "Pill held above rim")
    else:
        app.say("event", f"Pill settled inside {destination} · verified")
    return dict(
        completed=True,
        verified_location=destination,
        lift_height_mm=round(peak * 1000),
        final_height_mm=round(s["pill"][2] * 1000),
    )


def swing(joints, destination, percent, speed, shot=None):
    """Begin opening at a pass-through waypoint. Physics determines separation."""
    from hebbian_rua.client.contract.server_api import JobWaypoint

    end = list(joints)
    if destination == "far_cup":
        # Sweep left while raising and extending the wrist through release.
        end[:4] = [-1.88, 0.78, -0.86, -1.0]
        limit = 2.5
        if shot:
            end[3] += shot["wrist"]
            limit = shot["speed"]
    else:
        end[0] = {"cup": -0.28, "cap": 0.51}[destination]
        limit = {1: 0.55, 2: 1.8, 3: 2.2}[speed]
    mid = [x + (y - x) * percent / 100 for x, y in zip(joints, end)]
    return JobMove(
        goal=JobJointsGoal(joints=end),
        waypoints=[JobWaypoint(at=JobJointsGoal(joints=mid), gripper_opening=0.22)],
        max_joint_speed=limit,
    )


async def toss(app, destination, percent, speed):
    _, s = telemetry(app.launcher)
    source = location(s)
    if source == "gripper":
        source = min(("cup", "cap"), key=lambda t: math.dist(s[t][:2], s["pill"][:2]))
    if source not in ("cup", "cap") or source == destination:
        return dict(
            completed=False, reason="Need a pickup on the opposite side of the swing"
        )
    far = destination == "far_cup"
    if far and not far_ready(s):
        return dict(completed=False, reason="Cup 2 moved. Use Reset Scene.")
    if destination == "across":
        destination = "cup" if source == "cap" else "cap"
    if not s["held"]:
        pickup = await transfer(app, "", "gripper")
        if not pickup["completed"]:
            return pickup
    a = await app.check()
    _, s = telemetry(app.launcher)
    if (
        not s
        or not s["held"]
        or not cup_ready(s)
        or s["pill"][2] < 0.12
        or math.dist(s["pill"][:2], s[source][:2]) > 0.025
        or math.dist(s["cap"], [0.245, -0.094, 0]) > 0.003
    ):
        return dict(completed=False, reason="Raised grasp or swing origin unconfirmed")
    if far:
        app.state["phase"] = "Winding up"
        windup = JobMove(
            goal=JobJointsGoal(joints=[-0.9, -1.25, 1.25, 0.11, -1.54]),
            max_joint_speed=1.55,
        )
        ready = await app.arm.run_job(
            [windup], purpose="Wind up", expected_revision=a.revision
        )
        a = await app.check()
        _, s = telemetry(app.launcher)
        if (
            not isinstance(ready.phase, JobRunCompleted)
            or not s
            or not s["held"]
            or s["pill"][2] < 0.12
            or math.dist(s["pill"][:2], [0.19, 0.19]) > 0.055
        ):
            return dict(completed=False, reason="Windup grasp unconfirmed")
    if far and not far_ready(s):
        return dict(completed=False, reason="Cup 2 moved. Use Reset Scene.")
    _, s = telemetry(app.launcher)
    if not s or not s["held"]:
        return dict(completed=False, reason="Lost contact before swing")
    path = app.ROOT / ".local/arm-studio/arm-only-20cm-small.jsonl"
    end = swing(a.measured_joints, destination, 50, speed).goal.joints
    shot = learning.plan(path, s, destination, a.measured_joints, end, percent)
    move = swing(a.measured_joints, destination, shot["percent"], speed, shot)
    setting = (
        f" · {shot['speed']:.2f} rad/s limit · wrist {math.degrees(move.goal.joints[3]):.0f}°"
        if far
        else ""
    )
    app.say("event", f"Shot {shot['n']} · open at {shot['percent']:.1f}%{setting}")
    app.state["phase"] = "Fast throw · Cup 2" if far else f"Swing toward {destination}"
    start = a.measured_joints[0]
    travel = move.goal.joints[0] - start
    last_held = 0
    release = None
    async with asyncio.TaskGroup() as group:
        job = group.create_task(
            app.arm.run_job(
                [move], purpose="Moving release", expected_revision=a.revision
            )
        )
        while not job.done():
            arm = (await app.client.state()).arms[0]
            _, sample = telemetry(app.launcher)
            if sample and release is None:
                progress = (arm.measured_joints[0] - start) / travel
                if sample["held"]:
                    last_held = progress
                elif (
                    0.08 < last_held <= progress < 0.95
                    and sample["pill"][2] > 0.075
                    and arm.gripper_opening > a.gripper_opening + 0.003
                ):
                    release = round(100 * progress)
                    app.say(
                        "event",
                        f"Jaw contact lost mid-swing · about {release}% through",
                    )
            await asyncio.sleep(0.02)
    if not isinstance(job.result().phase, JobRunCompleted):
        return dict(completed=False, reason="Swing interrupted")
    await asyncio.sleep(0.45)
    _, final = telemetry(app.launcher)
    landing = location(final)
    if final and far and (final.get("release") or {}).get("stamp", 0) >= shot["stamp"]:
        if release is None:
            # Use measured release bearing if camera polling missed separation.
            origin = learning.polar(shot["source"])[0]
            release = round(
                100
                * (learning.polar(final["release"]["xyz"])[0] - origin)
                / shot["arc"]
            )
    if release is None or not final or final["held"]:
        return dict(
            completed=False,
            reason="Moving release unconfirmed. Check current pill location.",
        )
    hit = landing == destination
    learning.record(path, shot, final, hit)
    details = f"{shot['error_mm']} mm from centre"
    if shot["flight"]:
        rise = round(
            1000 * (max(pt[2] for pt in shot["flight"]) - shot["flight"][0][2])
        )
        details += f" · {shot['travel_mm']} mm across · {rise} mm rise"
    app.say("event", details)
    names = {"cup": "cup 1", "cap": "cap", "far_cup": "cup 2"}
    message = (
        f"Pill inside {names[landing]} · verified"
        if landing in names
        else "Landing outside verified container positions"
    )
    if not hit:
        message = f"Missed {names[destination]} · {message}"
    app.say("event", message)
    return dict(
        completed=True,
        release_percent_estimate=release,
        landing=landing,
        target_hit=hit,
        destination=destination,
        error_mm=shot["error_mm"],
        shot_number=shot["n"],
        tracked=bool(shot["flight"]),
    )
