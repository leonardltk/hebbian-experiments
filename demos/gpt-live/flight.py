"""Allowlisted single-shot RUA comparisons. No network, file or robot inputs."""

from dataclasses import dataclass
from math import atan2, hypot, cos, degrees, radians, sin, sqrt

RATES = (50, 100, 200, 500, 1000)
DEFAULT_HZ = 200
CUP_XY = (0.055, 0.20)


def cup_at(angle, radial_mm=0):
    """Position relative to the original hand arc. Positive pan is clockwise."""
    if (
        type(angle) is not int
        or type(radial_mm) is not int
        or not -22 <= angle <= 22
        or not (18 <= radial_mm <= 40 or angle == radial_mm == 0)
    ):
        raise ValueError("Outside practice sector")
    phase = NOMINAL_PHASE + radians(angle)
    radius = ARC_RADIUS + radial_mm / 1000
    return (PAN_AXIS_X + radius * sin(phase), radius * cos(phase))


# Half the previous opening area means sqrt(1/2) on each horizontal axis.
CUP_WIDTH_SCALE = sqrt(0.5)
CUP_HEIGHT_SCALE = 0.5
RIM_HEIGHT = 0.102 * CUP_HEIGHT_SCALE
RIM_RADIUS = 0.052 * CUP_WIDTH_SCALE
BASE_RADIUS = 0.037 * CUP_WIDTH_SCALE
BASE_HEIGHT = 0.012 * CUP_HEIGHT_SCALE
RIM_CLEAR_RADIUS = RIM_RADIUS - 0.002 * CUP_WIDTH_SCALE
SETTLE_RADIUS = 0.033 * CUP_WIDTH_SCALE
MAX_SPEED = 2.5
MAX_ACCELERATION = 5.0
MAX_JERK = 80.0


def inside_cup2(radius, height):
    # Relative to the cup origin. The capsule itself retains its size.
    return radius < SETTLE_RADIUS and 0.002 < height - BASE_HEIGHT < 0.013


@dataclass(frozen=True)
class Motion:
    label: str
    # Static simulation reset in degrees. Movement in joint radians.
    rest: tuple
    travel: tuple
    release: float = 0.50
    opening: float = 0.40

    @property
    def axes(self):
        return [i for i, d in enumerate(self.travel) if d != 0]


# The jaw starts opening at one continuous waypoint. All idle joint targets
# stay at their measured stationary angles for the whole move.
GRASP = (-85.35, -68.0, 17.0, 89.0, -90.0)
# Pan is the only moving arm joint. The gripper is a separate RUA resource.
# Use the exact SO-101 profile stops. Rounding the commands to ±110° would
# exceed the URDF range. Both the controller and the plant verify these limits.
PAN_LIMITS = (-1.91986, 1.91986)
PAN_A, PAN_B = map(degrees, PAN_LIMITS)
PAN_MID = (PAN_A + PAN_B) / 2

# Mount the stationary base facing the existing cup at zero pan. Rotate about
# the SO-101 shoulder axis so its world position and the cup stay unchanged.
MOUNT_YAW = radians(85.48785)
PAN_AXIS_X = 0.0388353
ARC_RADIUS = hypot(CUP_XY[0] - PAN_AXIS_X, CUP_XY[1])
NOMINAL_PHASE = atan2(CUP_XY[0] - PAN_AXIS_X, CUP_XY[1])
SWEEP_MOUNT = dict(
    position_meters=[
        PAN_AXIS_X * (1 - cos(MOUNT_YAW)),
        -PAN_AXIS_X * sin(MOUNT_YAW),
        0.0,
    ],
    yaw_radians=MOUNT_YAW,
)

DROP_RANGE = (20, 65)
DEFAULT_TRIGGER = 41.2
# The native 50 Hz controller needs an earlier waypoint to confirm the
# crossing within its own timing tolerance. Keep explicit manual choices.
DROP_TRIGGERS = {hz: 40.0 if hz == 50 else DEFAULT_TRIGGER for hz in RATES}
MODES = {
    "drop": Motion(
        "1 axis · Pan A → B",
        (PAN_A, -52.562, 6, 76.562, -90),
        (PAN_LIMITS[1] - PAN_LIMITS[0], 0, 0, 0, 0),
        DEFAULT_TRIGGER / 100,
    ),
    "wrist": Motion("1 axis · Wrist", GRASP, (0, 0, 0, -0.96, 0), 0.45),
    "pan": Motion(
        "2 axes · Wrist + pan", (-16, -45, -13, 91, -90), (-1.62, 0, 0, -1.56, 0)
    ),
}


def valid_trigger(pct):
    return (
        type(pct) in (int, float)
        and DROP_RANGE[0] <= pct <= DROP_RANGE[1]
        and round(pct, 1) == pct
    )


def select(mode, hz, trigger_pct=None):
    if (
        type(mode) is not str
        or mode not in MODES
        or type(hz) is not int
        or hz not in RATES
    ):
        raise ValueError("Select a listed RUA motion and control rate")
    m = MODES[mode]
    if mode == "drop":
        if trigger_pct is None:
            trigger_pct = DROP_TRIGGERS[hz]
        if (
            m.axes != [0]
            or len(m.rest) != 5
            or len(m.travel) != 5
            or not valid_trigger(trigger_pct)
        ):
            raise ValueError("Select a valid pan-only opening waypoint")
        return dict(mode=mode, hz=hz, label=m.label, trigger_pct=trigger_pct)
    if trigger_pct is not None:
        raise ValueError("Only the pan drop accepts a jaw trigger")
    if 3 not in m.axes or len(m.axes) > 2 or len(m.travel) != 5 or len(m.rest) != 5:
        raise ValueError("A trial requires a wrist flick with at most one other axis")
    return dict(mode=mode, hz=hz, label=m.label)


def summary(trial, result):
    # Distances compare actual 2-D errors to a stationary target at release
    # and on the first downward crossing, never a bounce or resting distance.
    drop = result.get("drop") if trial["mode"] == "drop" else None
    if trial["mode"] == "drop" and not drop:
        raise ValueError("Pan telemetry missing")
    if drop and not drop["valid"]:
        status = drop["reason"]
    elif not result["completed"]:
        status = "RUA stopped the motion"
    elif result["slip"]:
        status = "Grip lost before opening"
    elif result["arm_recontact"]:
        status = "Arm touched the pill again"
    elif result["clear_s"] is None:
        status = "No separation"
    elif not result.get("crossing_xyz"):
        status = "No clean rim-height crossing"
    elif not drop and (not result["upward"] or result["forward"] <= 0):
        status = "No upward throw toward the cup"
    elif result["hit"]:
        status = "Pill settled in Cup 2"
    else:
        status = "Miss"
    clean = status in ("Miss", "Pill settled in Cup 2")
    gain = result.get("gain_mm") if clean else None
    error = result["mm"] if clean else None
    headline = status
    if clean and drop:
        headline += f" · {error:.2f} mm off center at rim"
    elif clean:
        headline += (
            f" · {result['travel_mm']:.1f} mm flight · {error:.1f} mm off center at rim"
        )
    peaks = result["peak_rad_s"]
    names = ("Pan", "Lift", "Elbow", "Wrist", "Roll")
    speeds = " · ".join(
        f"{names[i]} {peaks[i]:.3f} rad/s" for i in MODES[trial["mode"]].axes
    )
    details = f"{trial['label']} · {trial['hz']} Hz\n{headline}\nPeaks · {speeds}"
    if drop:
        details = (
            f"Pan A {PAN_A:.2f}° → B {PAN_B:+.2f}° · {trial['hz']} Hz"
            f"\n{headline}\n{speeds} peak · {trial['trigger_pct']}% waypoint"
        )
        if drop.get("command_ms") is not None:
            details += (
                f"\nJaw command +{drop['command_ms']} ms at {drop['command_deg']:.2f}°"
            )
        if drop.get("release_ms") is not None:
            details += (
                f"\nPill free +{drop['release_ms']} ms at {drop['release_deg']:.2f}°"
                f" · {drop['release_speed']:.3f} rad/s"
            )
        if drop.get("end_deg") is not None:
            details += f"\nFinal pan {drop['end_deg']:+.2f}°"
        if result["hit"]:
            details += f"\nStable in Cup 2 for {result['settled_ms']} ms"
    elif clean:
        details += f"\n{gain:+.1f} mm toward the cup · {result['rise']:.3g} mm rise · {result['vz']:+.3f} m/s upward"
        if result["hit"]:
            details += f"\nStable inside Cup 2 for {result['settled_ms']} ms"
    return dict(
        **trial,
        drop=drop,
        simulation_only=True,
        hardware_export=False,
        clean=clean,
        hit=bool(clean and result["hit"]),
        headline=headline,
        details=details,
        gain_mm=gain,
        miss_mm=error,
        peaks=speeds,
        rise_mm=result["rise"],
        travel_mm=result.get("travel_mm") if clean else None,
        settled_ms=result["settled_ms"],
        release_xyz=result.get("release_xyz"),
        crossing_xyz=result.get("crossing_xyz"),
        release_velocity=result.get("release_velocity"),
        resting_xyz=result["resting_xyz"],
        held_drift_deg=result["held_drift_deg"],
        peak_rad_s=peaks,
    )


# Fingertip IK solutions for 10 mm radial increments, preserving 221 mm
# grip height and wrist pitch. The renderer checks each interpolated pose.
REACH_KNOTS = (
    (-0.91737996, 0.10471976, 1.33625898),
    (-0.85809381, 0.09067750, 1.29101509),
    (-0.79584476, 0.07006914, 1.24937440),
    (-0.73083799, 0.04280071, 1.21163605),
    (-0.66322518, 0.00872317, 1.17810079),
    (-0.59308653, -0.03239181, 1.14907712),
)


def drop_pose(reach):
    if type(reach) is not int or not 0 <= reach <= 50:
        raise ValueError("Reach must be 0 to 50 mm")
    j = min(4, reach // 10)
    a = reach / 10 - j
    lift, elbow, bend = [
        x + a * (y - x) for x, y in zip(REACH_KNOTS[j], REACH_KNOTS[j + 1])
    ]
    return (PAN_LIMITS[0], lift, elbow, bend, -radians(90))
