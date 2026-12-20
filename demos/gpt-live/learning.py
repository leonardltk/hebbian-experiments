"""Online error correction in polar coordinates around the arm pedestal."""

import json, math, time, uuid
from flight import RIM_HEIGHT

BASE = 0.03884


def clamp(x, a, b):
    return min(b, max(a, x))


def polar(p):
    return math.atan2(p[1], p[0] - BASE), math.hypot(p[0] - BASE, p[1])


def summary(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [
            dict(n=r["n"], mm=r["error_mm"], hit=r["hit"])
            for line in f
            if (r := decode(line)) and r.get("key") == "pitch-far_cup-left"
        ][-4:]


def last(path, key):
    if path.exists():
        with path.open() as f:
            rows = [r for line in f if (r := decode(line)) and r["key"] == key]
            if rows:
                return rows[-1]
    return {"n": 0, "bias": [0, 0]}


def decode(line):
    try:
        return json.loads(line)
    except ValueError:
        return None


def plan(path, scene, target, joints, end, requested):
    key = "pitch-" + target + ("-left" if end[0] < joints[0] else "-right")
    previous = last(path, key)
    angle, r = polar(scene[target])
    start, radius = polar(scene["pill"])
    arc = joints[0] - end[0]
    far = target == "far_cup"
    # Estimate angular lead from the time needed for the jaws to open
    # and the expected flight. Learn the residual from rim crossings.
    lead = 0.23 if far else math.copysign(0.23, arc)
    fraction = (angle - start - lead) / arc
    # Plan within the native joint speed limit. Positive range error
    # increases speed and flattens the wrist follow-through.
    dt, dp = previous["bias"]
    return dict(
        key=key,
        n=previous["n"] + 1,
        id=uuid.uuid4().hex,
        target=scene[target],
        source=scene["pill"],
        arc=arc,
        bias=[dt, dp],
        percent=requested or clamp((fraction + dt) * 100, 25, 80 if far else 75),
        far=far,
        speed=clamp(1.6 + (r - radius) * 0.95 + dp, 1.5, 2.5),
        wrist=clamp(dp * 0.18, -0.24, 0.48),
        fixed=bool(requested),
        stamp=time.monotonic(),
    )


def record(path, shot, final, hit):
    far = shot["far"]
    launch = final.get("release") or {}
    flight = final.get("flight", []) if launch.get("stamp", 0) >= shot["stamp"] else []
    point = final["pill"]
    if far and flight:
        rim = shot["target"][2] + RIM_HEIGHT
        for a, b in zip(flight, flight[1:]):
            if a[2] >= rim > b[2]:
                f = (a[2] - rim) / (a[2] - b[2])
                point = [x + f * (y - x) for x, y in zip(a, b)]
                break
    theta, r = polar(shot["target"])
    actual, distance = polar(point)
    dt, dp = shot["bias"]
    if not hit and (not far or flight):
        if not shot["fixed"]:
            dt += clamp(
                0.8 * math.remainder(theta - actual, 2 * math.pi) / shot["arc"],
                -0.08,
                0.08,
            )
        if far:
            dp += clamp((r - distance), -0.24, 0.24)
    shot.update(
        hit=hit,
        observed=point,
        resting=final["pill"],
        velocity=launch.get("velocity") if flight else None,
        travel_mm=round(1000 * math.dist(flight[0][:2], flight[-1][:2]))
        if flight
        else None,
        flight=flight,
        error_mm=round(1000 * math.dist(shot["target"][:2], point[:2])),
        bias=[clamp(dt, -0.22, 0.22), clamp(dp, -0.5, 1.0)],
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as f:
        f.write(json.dumps(shot) + "\n")
    return shot
