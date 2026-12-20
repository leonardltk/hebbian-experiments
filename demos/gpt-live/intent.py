"""Natural-language goal interface shared by speech and typed chat."""

import math
import flight

JOINTS = ["pan", "lift", "elbow", "bend", "roll"]
TARGETS = {
    "train": ["far_cup"],
    "trial": list(flight.MODES),
    "practice": ["far_cup"],
    "toss": ["cup", "cap", "across", "far_cup"],
    "place": ["cup", "cap"],
    "hold": ["pill"],
    "hover": ["cup", "cap"],
    "adjust": JOINTS,
    "angle": JOINTS,
    "opening": ["gripper"],
    "gesture": ["wave", "nod", "center"],
    "pause": ["seconds"],
    "inspect": ["scene"],
}
PROMPT = """You operate a simulated SO-101. Understand the user's desired outcome in any language, including indirect requests, corrections, references, conditions and conversational follow-ups. Use the latest measured world and conversation to resolve meaning. Infer a reasonable plan from object properties and available skills. There is no required command syntax. Distinguish asking, imagining, negating, and directing an action. For a question answer naturally from current evidence. If several materially different goals fit, ask a short clarifying question without moving. Don't act on background chatter. Don't invent objects, unsupported abilities or visual evidence. You have state measurements, not images.
For a clear request, compose the shortest ordered sequence to satisfy all constraints, including requested repetitions. Send one simulate call for the whole sequence. Don't execute any part of an impossible request without agreement. Skip already satisfied objectives. Use the action history to resolve reversals. The purple cap and near burgundy cup (cup 1, default cup) support pickup and placement. The teal cup (cup 2, far_cup) is at y=20 cm. It accepts simulated drops and throws. For a left-to-right sweep, a timed drop, A to B or pan alone use trial(drop) by itself. It starts with the pill between both jaws at A, moves only pan at the maximum RUA settings, opens the jaws at the calibrated waypoint and continues to B. The other arm angles stay fixed. Read recent_simulation_replay for actual timing, speed and outcome. Keep replay results separate from the live tabletop. Report startup only until the measurement is available. For a request to try a specific control frequency, compare degrees of freedom, or run a single wrist flick, use trial alone for one measured throw in an isolated RUA simulation. Choose the appropriate available arm axes. A faster control rate affects sampling and never raises the 2.5 rad/s speed limit. Never offer an unrestricted wrist or hardware export. For an ordinary request to throw into Cup 2 from rest or replay a two-axis shot, call trial(pan) with value 0. Use trial(wrist) for wrist-only. For a request to pick up the pill from a container then toss it to Cup 2, use toss(far_cup) with value 0 for adaptive release timing using only joint motion and gripper opening. The target may be out of range. Respect explicit timing requests. For reinforcement learning, learning a flick from rest, or training until the first hit, call train(far_cup) alone with value 0. This starts a separate simulated training scene. Report startup only and never claim a hit without evidence. For deliberate Cup 2 practice or a request to retry after a miss outside pickup positions, use practice(far_cup) alone. Explain that this restores the scene before starting and uses saved throw measurements. Default to three attempts. Stop on a hit. Never initiate practice without a request. Containers cannot be moved. Only the pill can be picked up. While holding it you can place it, toss it, inspect or pause. For other requests to throw or let go during a pickup transfer use toss alone, which includes pickup if needed. Infer the intended target from context. For an undirected throw use across (toward the opposite container). Report the observed landing separately from release. A toss can miss and require a scene reset. Use place for ordinary transfers. An unqualified pickup ends holding. Never guess a destination. For motion at a specified joint angle use absolute angle, for incremental change use adjust. Report only measured outcomes and any incomplete steps. The controller handles retries. Report hits and misses from target_hit and attempts. Never retry failures yourself or repeat a successful command without a new request. Keep replies concise in the user's language."""
FIELDS = dict(
    operation=dict(type="string", enum=list(TARGETS)),
    target=dict(type="string", enum=sorted({t for ts in TARGETS.values() for t in ts})),
    value=dict(
        type="integer",
        description="Degrees, percent, seconds or trial Hz. Zero when unused.",
    ),
    speed=dict(
        type="integer",
        enum=[1, 2, 3],
        description="1 slow, 2 normal, 3 fast. Manipulation uses calibrated speed.",
    ),
)
TOOL = dict(
    type="function",
    name="simulate",
    strict=True,
    description="""Execute up to 12 ordered steps. trial(drop/wrist/pan) runs a measured pan-only A to B drop, wrist-only throw or wrist-and-pan throw respectively at Cup 2. Use drop for a one-axis lateral sweep. Its value is control Hz (50/100/200/500/1000, 0 defaults to 200). train(far_cup) alone with value 0 starts continuous single-flick learning until first hit or Stop. practice(far_cup) alone resets and learns across 1–5 attempts (value, default 0 for three). toss(cup/cap/across/far_cup) swings from the opposite container and starts opening mid-motion. Value 0 learns from measured misses and allows up to three attempts for cups with automatic scene reset between misses or specify 25–75 percent of swing. place(cup/cap) picks up and deposits the pill or places a held pill. hold(pill) picks up and keeps holding. hover(cup/cap) positions empty hand above target. gesture(wave/nod/center) once. adjust(joint) signed change ±35 degrees. angle(joint) absolute degrees. Positive pan goes left on screen. opening(gripper) 0 closed to 100 open. pause(seconds) 1-10. inspect(scene) reads state.""",
    parameters=dict(
        type="object",
        additionalProperties=False,
        required=["ack", "steps"],
        properties=dict(
            ack=dict(
                type="string",
                description="Brief acknowledgment of the intended outcome.",
            ),
            steps=dict(
                type="array",
                items=dict(
                    type="object",
                    additionalProperties=False,
                    required=list(FIELDS),
                    properties=FIELDS,
                ),
            ),
        ),
    ),
)
LIMITS = [109, 99, 96, 94, 155]


def validate(args, world):
    """Check the full proposal before any motion, then recheck each step."""
    if (
        not isinstance(args, dict)
        or set(args) != {"ack", "steps"}
        or not isinstance(args["ack"], str)
    ):
        raise ValueError("Invalid proposal")
    steps = args["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 12:
        raise ValueError("Plan requires 1–12 steps")
    location = world["pill_location"]
    angles = list(world.get("degrees") or [])
    for step in steps:
        if not isinstance(step, dict) or set(step) != set(FIELDS):
            raise ValueError("Invalid step")
        op, t, v, s = (step[k] for k in FIELDS)
        if (
            not isinstance(op, str)
            or t not in TARGETS.get(op, [])
            or type(v) != int
            or type(s) != int
            or s not in (1, 2, 3)
        ):
            raise ValueError("Unsupported operation or target")
        if location == "gripper" and op not in (
            "place",
            "toss",
            "hold",
            "inspect",
            "pause",
        ):
            raise ValueError("Place the held pill before moving the arm independently")
        if op == "trial":
            if len(steps) != 1:
                raise ValueError("Start an isolated trial separately")
            flight.select(t, v or flight.DEFAULT_HZ)
            continue
        if op == "train":
            if len(steps) != 1 or v != 0:
                raise ValueError("Start training separately")
            continue
        if op == "practice":
            if len(steps) != 1 or not 0 <= v <= 5:
                raise ValueError(
                    "Cup 2 practice requires one step and at most five attempts"
                )
            continue
        if op == "toss":
            if location not in ("cup", "cap", "gripper") or location == t:
                raise ValueError("Need a swing from the opposite container")
            if v != 0 and not 25 <= v <= 75:
                raise ValueError("Opening waypoint outside 25–75%")
            location = "unconfirmed"
            angles = []
            continue
        if op in ("place", "hold", "hover"):
            if location not in ("cap", "cup", "gripper"):
                raise ValueError("Tabletop pose unavailable")
            location = t if op == "place" else "gripper" if op == "hold" else location
            angles = []
        if op == "opening" and not 0 <= v <= 100:
            raise ValueError("Opening outside 0–100%")
        if op == "pause" and not 1 <= v <= 10:
            raise ValueError("Pause outside 1–10 seconds")
        if op == "gesture":
            angles = [0, -47, 18, 26, 0]
        if op in ("angle", "adjust"):
            j = JOINTS.index(t)
            if op == "adjust" and abs(v) > 35:
                raise ValueError("Adjustment exceeds 35 degrees")
            target = v if op == "angle" else angles[j] + v if angles else None
            if target is not None:
                if not math.isfinite(target) or abs(target) > LIMITS[j]:
                    raise ValueError("Joint limit exceeded")
                if angles:
                    angles[j] = target
        elif op not in ("pause", "opening") and v != 0:
            raise ValueError("Unexpected step value")
    return steps
