"""The physical layout and joint waypoints share this one calibration."""

from math import cos, sin

PAN_X = 0.0388353
PLATE = (PAN_X + 0.19, 0.0)
PLATE_R = 0.084
FOOD_R = 0.016
STAGING_ANGLE = 0.89
# Pan radius (m) and three flex angles (radians) for a down-facing tool,
# centreline z=45 mm. Wrist roll compensates the tool-frame offset.
LANES = {
    "tomato": (0.145, -0.40359, 0.57838, 1.39600),
    "cucumber": (0.190, -0.01473, 0.17793, 1.40759),
    "carrot": (0.235, 0.40780, -0.39853, 1.56152),
}
ROLL = -0.0413  # Slight inward bias to compensate for radial slip on the pan arc.
HOME = [-1.45, -0.42, 0.22, 1.235, ROLL]


def origin(item):
    r = LANES[item][0]
    return PAN_X + r * cos(STAGING_ANGLE), r * sin(STAGING_ANGLE)


def sweep(item):
    """Approach behind the slice, lower, pan forward, lift and park."""
    r, lift, flex, wrist = LANES[item]
    start = -1.175
    end = -0.019 / r
    down = [lift, flex, wrist, ROLL]
    raised = [lift, flex - 0.265, wrist, ROLL]
    return [
        ("approach", [start, *raised], 1.2),
        ("lower", [start, *down], 0.65),
        ("plate", [end, *down], 0.58),
        ("lift", [end, *raised], 0.65),
        ("park", HOME, 1.25),
    ]
