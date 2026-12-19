"""Project a tracked 2-D marker into the SO-101 gripper's vertical plane."""

import sys

import mujoco as mj
import numpy as np

from experiments.simulator import FIXTURE
from video import FPS, H, W

sys.path.insert(0, str(FIXTURE.parent))
from so101_model import So101MujocoModelPin

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# Screen-right is +Y for an observer facing the robot, up is +Z.
ORIGIN = np.array([0, 0.212])
SPAN = np.array([0.144, 0.108])


def model_path():
    path = So101MujocoModelPin.load().model_path
    if not path.is_file():
        raise RuntimeError(
            "Pinned model absent. This demo does not fetch or install assets."
        )
    return path


def yz_from_pixels(xy):
    return ORIGIN + SPAN * (xy / [W / 2, H / 2] - 1) * [1, -1]


def project(target):
    """Seed the flourish, then correct Y/Z with a minimum-norm Jacobian update."""
    m = mj.MjModel.from_xml_path(str(model_path()))
    if [m.joint(i).name for i in range(m.njnt)] != JOINTS + ["gripper"]:
        raise RuntimeError("Unexpected joint order.")
    data = mj.MjData(m)
    tip = m.body("gripper_frame_link").id
    jac = np.empty((3, m.nv))
    out = []
    for desired in target:
        x, y = (desired - ORIGIN) / SPAN
        # Roll follows the sweep. Height is shared across the other three pitch axes.
        data.qpos[:5] = [
            -0.71 * x,
            -0.75 - 0.13 * y,
            0.45 - 0.24 * y,
            0.61 - 0.19 * y,
            0.52 * x + 0.18 * y,
        ]
        for _ in range(8):
            mj.mj_forward(m, data)
            error = desired - data.xpos[tip, 1:]
            if np.linalg.norm(error) < 0.00001:
                break
            mj.mj_jacBody(m, data, jac, None, tip)
            data.qpos[:4] += np.linalg.lstsq(jac[1:, :4], error, rcond=None)[0]
        else:
            raise ValueError("Unreachable point.")
        q = data.qpos[:5]
        if (
            not np.isfinite(q).all()
            or np.any(q < m.jnt_range[:5, 0] + 0.10)
            or np.any(q > m.jnt_range[:5, 1] - 0.10)
        ):
            raise ValueError("Retargeted joint outside the buffered model range.")
        out.append(q.copy())
    return np.asarray(out)


def plan(smooth, *, compensate=True):
    """Select sparse poses. Keep the source clock intact, including on slower runs."""
    t = np.arange(len(smooth)) / FPS
    yz = yz_from_pixels(smooth)
    knots = np.linspace(0, t[-1], round(t[-1]) + 1)
    goals = np.stack([np.interp(knots, t, col) for col in yz.T], axis=1)
    if compensate:
        # Fixed feed-forward from the first uncorrected trial. Only the commands
        # get a lead. Neither source frames nor reported timestamps are shifted.
        ahead = np.stack([np.interp(t + 0.15, t, col) for col in yz.T], axis=1)
        basis = np.column_stack(
            [np.interp(t, knots, col) for col in np.eye(len(knots))]
        )
        fit = np.linalg.lstsq(basis, ahead, rcond=None)[0]
        sampled = np.column_stack([np.interp(knots, t, col) for col in ahead.T])
        goals[1:-1] = 0.50 * sampled[1:-1] + 0.50 * fit[1:-1]
        goals[:, 1] += 0.004
        knots[-1] -= 0.12
        goals = np.clip(goals, ORIGIN - SPAN, ORIGIN + SPAN)
    q = project(goals)
    x, y = ((goals - ORIGIN) / SPAN).T
    q[:, 4] = 0.18 * x + 0.16 * y - 0.22 * np.gradient(x)
    # RUA requires at least one through-moving joint at interior knots.
    # A reversing gesture can maintain a continuous roll along its travelled arc.
    delta = np.diff(q, axis=0)
    if not np.all(np.any(delta[1:] * delta[:-1] > 1e-6, axis=1)):
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(goals, axis=0), axis=1))]
        if arc[-1] > 0:
            q[:, 4] = 0.65 * (arc / arc[-1] - 0.5)
    if np.any(np.max(np.abs(np.diff(q, axis=0)), axis=1) < 0.001):
        raise ValueError(
            "Repeated keyframe. Trim holds or use a slower continuous gesture."
        )
    return t, yz, knots, q
