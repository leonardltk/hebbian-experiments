"""Visual feedback for a fixed SO-101 camera. This module never sees the MuJoCo state."""

import json
import math
import flight

MAX_ATTEMPTS = 6
MAX_HISTORY = 5

PROMPT = """You are the release-timing coach for a simulated SO-101. Review only the supplied
chronological camera frames and encoder readings. A small brown capsule should fall
into the teal cup. A recording labeled reference is a verified centered drop if supplied. All other recordings are misses at the current fixed target. Track only the pill leaving the jaws, ignoring the purple supply cap, spare pill and previous misses. No other camera is available.
Identify where the capsule passes the rim before it bounces. Compare with the reference if supplied. Otherwise use motion relative to the visible rim.
The camera is high on the arm's right, looking down. Near the cup, increasing
pan carries the hand from the far side (upper image) toward the camera
(lower image). Motion in depth matters more than horizontal screen position.
The rim is 73.5 mm across. The dotted path has a 201 mm radius. The fitted camera rim reports the estimated cup center outside this path in mm and pan angle (increasing toward B). Reach_mm is the current extra radius. Choose an absolute extra radius 0 to 50 mm for the next grasp at A, plus a jaw waypoint. The arm presets reach before A and holds it during the pan. Account for the outward drift caused by the tangential flight and the changed sweep speed. Use estimated distances, not ground truth. Explain the signed change in reach in mm and how timing changes the along-arc error.
Pan increases continuously from -110 to +110 degrees. You select the jaw waypoint
as percent of that sweep. Choose earlier, same or later in pan travel, and the actual
percentage to try. Estimate an adjustment from image displacement, measured
pan speed and jaw delay. The free capsule keeps moving as it falls. RUA retimes the
path for each waypoint. Adjusted runs have a no-grip follow-through waypoint
25 percentage points after the release. This can lower the speed at release.
Compare recent results, and never repeat an unsuccessful setting. If the view
or signals are insufficient choose unclear. Do not claim success, invent precise
world positions or use the final bounce as a measurement of the first impact.
Write a concise visual observation tied to specific frames, what the encoder
readings show, and a short prediction for the next attempt. Avoid jargon."""

TOOL = dict(
    type="function",
    name="choose_release",
    strict=True,
    description="Choose the next reach and jaw opening for one simulated pan sweep.",
    parameters=dict(
        type="object",
        additionalProperties=False,
        required=[
            "observation",
            "signals",
            "direction",
            "trigger_tenths",
            "reach_mm",
            "prediction",
        ],
        properties=dict(
            observation=dict(type="string"),
            signals=dict(type="string"),
            direction=dict(type="string", enum=["earlier", "later", "same", "unclear"]),
            reach_mm=dict(
                type="integer",
                minimum=0,
                maximum=50,
                description="Absolute extra radius from original arc, mm",
            ),
            trigger_tenths=dict(
                type="integer",
                minimum=int(10 * flight.DROP_RANGE[0]),
                maximum=int(10 * flight.DROP_RANGE[1]),
                description="Percent of pan travel in tenths of one percent.",
            ),
            prediction=dict(type="string"),
        ),
    ),
)


class ReviewError(ValueError):
    pass


def record(n, hz, pct, frames):
    """Record the camera stream. Select frames by clock and commanded jaw angle only."""
    if len(frames) < 25:
        raise ReviewError("Camera recording incomplete")
    prev = -1
    for f in frames:
        values = f["sensor"]
        if (
            len(values) != 5
            or not all(math.isfinite(x) for x in values)
            or values[0] <= prev
            or not f["frame"].startswith("/9j/")
        ):
            raise ReviewError("Missing or invalid webcam signals")
        prev = values[0]
    start = next((i for i, x in enumerate(frames) if x["sensor"][2] > 0.01), None)
    if start is None:
        raise ReviewError("No pan motion recorded")
    held = frames[start]["sensor"][4]
    jaw = next(
        (i for i, x in enumerate(frames) if i > start and x["sensor"][4] > held + 0.1),
        None,
    )
    ids = {0, start, len(frames) - 1, len(frames) // 4, 3 * len(frames) // 4}
    if jaw is not None:
        ids.update(
            jaw + k
            for k in (-5, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 25)
            if 0 <= jaw + k < len(frames)
        )
    return dict(
        n=n,
        hz=hz,
        trigger_pct=pct,
        frames=frames,
        selected=sorted(ids),
        opening_index=jaw,
    )


def camera_input(recordings):
    # Build an explicit allowlist. No world pose, lane name, ground-truth
    # contacts, score, trail, inset or chat transcript enters this request.
    content = []
    for rec in recordings:
        if rec["opening_index"] is None:
            raise ReviewError("No jaw opening visible in encoder data")
        frames = rec["frames"]
        ids = rec["selected"]
        if rec is not recordings[-1]:
            j = rec["opening_index"]
            ids = sorted({0, j + 3, j + 8, j + 10, len(frames) - 1})
        if any(i >= len(frames) for i in ids):
            raise ReviewError("Incomplete camera recording")
        header = dict(
            run=rec["n"],
            reference=bool(rec.get("reference")),
            hz=rec["hz"],
            waypoint_pct=rec["trigger_pct"],
            reach_mm=rec.get("reach", 0),
            camera_rim=rec.get("fit"),
            columns=["frame_ms", "pan_deg", "pan_rad_s", "jaw_deg", "jaw_target_deg"],
        )
        content.append(dict(type="input_text", text=json.dumps(header)))
        for i in ids:
            f = frames[i]
            content.append(
                dict(type="input_text", text=json.dumps(f["sensor"], allow_nan=False))
            )
            content.append(
                dict(
                    type="input_image",
                    detail="high",
                    image_url="data:image/jpeg;base64," + f["frame"],
                )
            )
    return content


async def choose(client, model, recordings):
    content = camera_input(recordings)
    previous = recordings[-1]["trigger_pct"]
    used = [
        (r["trigger_pct"], r.get("reach", 0))
        for r in recordings
        if not r.get("reference")
    ]
    for revision in range(2):
        response = await client.responses.create(
            model=model,
            instructions=PROMPT,
            input=[dict(role="user", content=content)],
            tools=[TOOL],
            tool_choice={"type": "function", "name": "choose_release"},
            parallel_tool_calls=False,
            store=False,
        )
        calls = [
            x
            for x in response.output
            if x.type == "function_call" and x.name == "choose_release"
        ]
        if response.status != "completed" or len(calls) != 1:
            raise ReviewError("Incomplete GPT review")
        out = json.loads(calls[0].arguments)
        direction = out["direction"]
        if direction == "unclear":
            raise ReviewError(
                "GPT could not resolve the miss. " + out["observation"][:230]
            )
        value = out["trigger_tenths"]
        if type(value) != int or not flight.valid_trigger(value / 10):
            raise ReviewError("Invalid opening waypoint")
        pct = value / 10
        reach = out["reach_mm"]
        if type(reach) is not int or not 0 <= reach <= 50:
            raise ReviewError("Invalid reach")
        if (pct, reach) not in used and direction == (
            "earlier" if pct < previous else "later" if pct > previous else "same"
        ):
            for field in ("observation", "signals", "prediction"):
                if not isinstance(out[field], str) or not out[field].strip():
                    raise ReviewError("GPT feedback is incomplete")
            return dict(
                direction=direction,
                reach=reach,
                trigger_pct=pct,
                observation=out["observation"][:420],
                signals=out["signals"][:300],
                prediction=out["prediction"][:300],
                frames=len(recordings[-1]["selected"]),
                model=response.model,
                reviewed=[r["n"] for r in recordings],
            )
        content.append(
            dict(
                type="input_text",
                text=f"Your choice {direction} at {pct}% repeats a prior setting or conflicts with the direction. Choose a new setting relative to {previous}%.",
            )
        )
    raise ReviewError("GPT gave inconsistent release directions")
