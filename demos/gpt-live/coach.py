"""Five-attempt multimodal review. Only the server calls OpenAI."""

import base64
import json
import math

WINDOW = 5
TILT_RANGE = (-12, 12)
RELEASE_RANGE = (0.05, 0.65)
METRICS = "n travel_mm gain_mm rejections entered settled_ms final_offset_mm cup_only_after_release rest_tilt_deg start_radians held_drift_deg hand_velocity_peak peak_bend_deg grip_minus_peak_ms grip_at_peak rising_at_peak hit completed reward mm rise vz forward grip_velocity arm_recontact first_free_velocity first_free_ms grip_ms opening_ms peak_ms wrist_peak_rad_s wrist_grip_rad_s bend_at_grip_loss_deg clear_s slip wrist_fraction release_xyz release_velocity joint_velocity crossing_xyz resting_xyz flight_xyz job".split()
PROMPT = """Plan one physical wrist flick from a stationary two-pad grasp at Cup 2 in MuJoCo. Cup 2 is 20 cm along world +y. Read the measured scene, then choose the complete throw. You can use the provided reference for a first attempt. Positive rest_tilt_deg subtracts that many degrees from the 17° elbow before reset. The wrist starts at +89° bend and −90° roll with its camera above. Only wrist bend and jaw opening move during the flick. Flex toward a smaller wrist angle to throw upwards. No backswing. Review the last throws and briefly give an observation, hypothesis, change and measurable prediction using hand_velocity_peak, grip_at_peak, grip_minus_peak_ms, first_free_velocity, arm_recontact and final launch. Prioritize a rising release toward the opening. Judge progress by travel and gain before downward rim crossing. Reject a drop, rebound or early slip even if it ends up in the cup.
Images are chronological sampled simulator video, row-major. Each tile has an attempt and millisecond label matching the signals. Signals per tile are [ms, joint radians including jaw, joint rad/s including jaw, fixed/moving pad contact flags, pill xyz metres, pill velocity m/s, jaw command rad]. World +y points downrange, +z up. The pedestal is at x=.039,y=0. Pan around -1.49 points toward the cup. Wrist flex has negative angular velocity. Use its speed magnitude to compare attempts. mm is horizontal miss at descending rim crossing or final 3D distance if no crossing. rise is free-flight mm. vz and forward are launch m/s after final arm contact. grip_ms means loss of bilateral grip, clear_s means final arm separation. grip_velocity is pill velocity at loss of two-pad grip. first_free_velocity measures the first separation lasting at least 20 ms. arm_recontact means the pill subsequently struck the hand again. Avoid rebounds. If no clear_s, the pill never fully left the arm. Aim for both upward and forward velocity. Compare wrist speed at grip loss with its peak and check for early slips or late finger contact.
Choose rest_tilt_deg (reset only), wrist_goal (absolute bend target in radians below the starting angle), release_fraction (fraction of wrist travel at the sole waypoint that starts jaw opening), and opening (normalized jaw opening). Use a fast continuous flick. RUA speed, acceleration and jerk limits are fixed at 2.5, 5 and 80 in radian-second units. If a prior proposal was rejected, fix that issue without counting it as a throw."""


class Rejected(ValueError):
    pass


class NoEvidence(ValueError):
    pass


def compact(row):
    out = {k: row[k] for k in METRICS if k in row}
    if row.get("coach"):
        out["prediction"] = row["coach"].get("prediction")
        out["motion"] = row["coach"].get("motion")
    return out


def number(lo, hi):
    return dict(type="number", minimum=lo, maximum=hi)


def obj(props):
    return dict(
        type="object",
        properties=props,
        required=list(props),
        additionalProperties=False,
    )


def schema(limits):
    motion = obj(
        dict(
            rest_tilt_deg=number(*TILT_RANGE),
            wrist_goal=number(limits[3][0], min(1.45, limits[3][1])),
            release_fraction=number(*RELEASE_RANGE),
            opening=number(0.08, 0.55),
        )
    )
    return obj(
        dict(
            observation=dict(type="string"),
            hypothesis=dict(type="string"),
            change=dict(type="string"),
            prediction=dict(type="string"),
            gaps=dict(type="string"),
            motion=motion,
        )
    )


def validate(motion, limits):
    def check(value, lo, hi):
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not lo <= value <= hi
        ):
            raise Rejected(f"Value outside [{lo}, {hi}]")

    if set(motion) != {"rest_tilt_deg", "wrist_goal", "release_fraction", "opening"}:
        raise Rejected("Expected reset tilt, wrist goal and jaw release only")
    check(motion["rest_tilt_deg"], *TILT_RANGE)
    check(motion["wrist_goal"], limits[3][0], min(1.45, limits[3][1]))
    check(motion["release_fraction"], *RELEASE_RANGE)
    check(motion["opening"], 0.08, 0.55)


def evidence(packet, folder):
    ids = list(range(max(1, packet["n"] - WINDOW + 1), packet["n"] + 1))
    if [r["n"] for r in packet["history"]] != ids:
        raise NoEvidence("History mismatch")
    images = []
    gaps = []
    available = False
    for row in packet["history"]:
        n = row["n"]
        if any(
            row.get(k) is not None
            for k in ("mm", "vz", "grip_ms", "release_xyz", "rise", "flight_xyz")
        ):
            available = True
        try:
            signals = json.loads((folder / f"{n}.json").read_text())
            if signals["n"] != n or not signals["samples"]:
                raise ValueError
            row["signals"] = signals["samples"]
            available = True
        except (OSError, ValueError, KeyError, TypeError):
            gaps.append(f"#{n} sampled signals")
        try:
            image = (folder / f"{n}.jpg").read_bytes()
            if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
                raise ValueError
            images.extend(
                [
                    dict(type="input_text", text=f"Throw #{n}"),
                    dict(
                        type="input_image",
                        detail="high",
                        image_url="data:image/jpeg;base64,"
                        + base64.b64encode(image).decode(),
                    ),
                ]
            )
            available = True
        except (ValueError, OSError):
            gaps.append(f"#{n} video")
    if ids and not available:
        raise NoEvidence("No video or measured signals remain")
    return ids, images, gaps


async def propose(client, model, packet, folder):
    import copy

    packet = copy.deepcopy(packet)
    ids, images, gaps = evidence(packet, folder)
    packet["missing"] = gaps
    tool = dict(
        type="function",
        name="propose_flick",
        strict=True,
        description="Propose one simulated wrist flick.",
        parameters=schema(packet["limits"]),
    )
    content = [
        dict(type="input_text", text=json.dumps(packet, allow_nan=False)),
        *images,
    ]
    response = await client.responses.create(
        model=model,
        input=[dict(role="user", content=content)],
        instructions=PROMPT,
        tools=[tool],
        tool_choice={"type": "function", "name": "propose_flick"},
        parallel_tool_calls=False,
        store=False,
    )
    if response.status != "completed":
        raise ValueError("Incomplete review")
    [call] = [
        c
        for c in response.output
        if c.type == "function_call" and c.name == "propose_flick"
    ]
    data = json.loads(call.arguments)
    for k in ("observation", "change", "prediction", "hypothesis", "gaps"):
        if not isinstance(data[k], str) or (k != "gaps" and not data[k].strip()):
            raise ValueError(k)
    return dict(
        **data,
        model=response.model,
        response_id=response.id,
        trials=ids,
        missing=gaps,
        video_count=len(images) // 2,
    )
