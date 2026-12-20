"""Natural-language goal interface shared by speech and typed chat."""

import math

JOINTS = ["pan", "lift", "elbow", "bend", "roll"]
TARGETS = {
    "toss": ["cup", "cap", "across"],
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
For a clear request, compose the shortest ordered sequence to satisfy all constraints, including requested repetitions. Send one simulate call for the whole sequence. Don't execute any part of an impossible request without agreement. Skip already satisfied objectives. Use the action history to resolve reversals. A container can be emptied by placing its contents in the other container; the containers themselves are stationary. Only the pill can be picked up. While holding it you can place it, toss it, inspect or pause. For any request to throw or let go during motion use toss alone, which includes pickup if needed. Infer the intended target from context. For an undirected throw use across (toward the opposite container). Report the observed landing separately from release. A toss can miss and require a scene reset. Use place for ordinary transfers. An unqualified pickup ends holding. Never guess a destination. For motion at a specified joint angle use absolute angle, for incremental change use adjust. Report only measured outcomes and any incomplete steps. Never retry failures or repeat a successful command without a new request. Keep replies concise in the user's language."""
FIELDS = dict(
    operation=dict(type="string", enum=list(TARGETS)),
    target=dict(type="string", enum=sorted({t for ts in TARGETS.values() for t in ts})),
    value=dict(
        type="integer", description="Degrees, percent or seconds. Zero when unused."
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
    description="""Execute up to 12 ordered steps. toss(cup/cap/across) swings from the opposite container and starts opening mid-motion. Value 0 defaults to halfway or specify 25–75 percent of swing. place(cup/cap) picks up and deposits the pill or places a held pill. hold(pill) picks up and keeps holding. hover(cup/cap) positions empty hand above target. gesture(wave/nod/center) once. adjust(joint) signed change ±35 degrees. angle(joint) absolute degrees. Positive pan goes left on screen. opening(gripper) 0 closed to 100 open. pause(seconds) 1-10. inspect(scene) reads state.""",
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
