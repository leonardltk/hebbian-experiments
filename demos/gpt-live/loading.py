"""Simulation-only cap pickup using MuJoCo position actuators and free capsules."""

import math
import numpy as np
import flight

# Calibrated from the SO-101 fingertip midpoint at each pocket, in radians.
POCKETS = [
    (
        [-0.14029, -0.67677, 0.78929, 1.45828, -1.58366],
        [-0.14029, -0.6408, 0.92904, 1.28256, -1.58366],
    ),
    (
        [0.13194, -0.65274, 0.77372, 1.44982, -1.31144],
        [0.13194, -0.6153, 0.91202, 1.27407, -1.31144],
    ),
]
PINCH = 0.005
HOME = np.r_[0.0, np.radians(flight.MODES["drop"].rest[1:]), 0.066]


def prepare(a, mj, previous, reset_only, second):
    """Return measured setup frames. Only initialize objects when restocking."""
    m, d = a.m, a.d
    frames = []
    if previous is not None:
        q = np.asarray(previous, dtype=float)
        if q.shape != d.qpos.shape or not np.isfinite(q).all():
            raise ValueError("Invalid previous viewer pose")
        d.qpos[:] = q
        d.qvel[:] = 0
        d.ctrl[:] = np.clip(q[-6:], *m.actuator_ctrlrange.T)
        mj.mj_forward(m, d)

    def move(target, seconds, label, settle=0.2):
        src = d.ctrl.copy()
        target = np.asarray(target)
        dist = max(abs(target - src))
        seconds = max(
            seconds,
            1.875 * dist / flight.MAX_SPEED,
            math.sqrt(5.78 * dist / flight.MAX_ACCELERATION),
            (60 * dist / flight.MAX_JERK) ** (1 / 3),
        )
        if np.any(target < m.actuator_ctrlrange[:, 0]) or np.any(
            target > m.actuator_ctrlrange[:, 1]
        ):
            raise ValueError("Pickup outside actuator limits")
        count = math.ceil(seconds * 200)
        for i in range(count + round(settle * 200)):
            u = min(1.0, (i + 1) / count)
            d.ctrl[:] = src + (target - src) * u**3 * (10 - 15 * u + 6 * u * u)
            mj.mj_step(m, d, nstep=5)
            if i % 6 == 0:
                frames.append(
                    (label, d.qpos.copy(), float(d.qvel[-6]), float(d.ctrl[-1]))
                )

    if previous is not None:
        move(HOME, 1.1, "Return from B" if second else "Returning to rest")
    if not second:
        # Keep the cup stationary across a refill. Only a new challenge
        # can move it, and only before picking up a fresh pair.
        old = (
            d.joint("far_cup_pose").qpos[:2].copy()
            if previous is not None
            else np.array(flight.CUP_XY)
        )
        a.reset()
        cup = d.joint("far_cup_pose")
        dest = cup.qpos[:2].copy()
        if np.linalg.norm(dest - old) > 0.001:
            for u in np.linspace(0, 1, 23):
                frame = d.qpos.copy()
                index = int(m.joint("far_cup_pose").qposadr[0])
                frame[index : index + 2] = old + (dest - old) * u * u * (3 - 2 * u)
                frames.append(("Position cup", frame, 0.0, HOME[-1]))
        if previous is not None:
            frames.extend([("Cap refilled", d.qpos.copy(), 0.0, HOME[-1])] * 10)
    if reset_only:
        return frames
    if second:
        # Identical rigid bodies. Change which one is tracked for scoring,
        # preserving both world poses, including the previous landing.
        for field in ("qpos", "qvel"):
            x = getattr(d.joint("pill_pose"), field)
            y = getattr(d.joint("spare_pose"), field)
            x[:], y[:] = y.copy(), x.copy()
        mj.mj_forward(m, d)
    high, low = POCKETS[int(second)]
    pill = d.joint("pill_pose")
    if (
        np.linalg.norm(pill.qpos[:3] - [0.064 if second else 0.032, 0.117, 0.00842])
        > 0.003
    ):
        raise ValueError("Pill outside its pickup position")
    move(high + [0.066], 1.2, "Approach cap")
    move(low + [0.066], 0.8, "Lower to pill")
    move(low + [PINCH], 0.4, "Close jaws")
    if not a.pads <= a.contacts():
        raise ValueError("Both jaws did not make contact")
    move(high + [PINCH], 0.55, "Lift from cap")
    if not a.pads <= a.contacts() or pill.qpos[2] < 0.02:
        raise ValueError("Pill did not clear cap")
    move(np.r_[high[0], HOME[1:5], PINCH], 1.2, "Lift clear")
    move(np.r_[a.start[:5], PINCH], 2.1, "Carry to A", 0.95)
    if (
        not a.pads <= a.contacts()
        or pill.qpos[2] < 0.18
        or max(abs(d.qvel[-6:])) > 0.001
        or max(abs(d.qpos[-6:-1] - a.start[:5])) > 0.002
    ):
        raise ValueError("Stationary two-jaw grasp at A not confirmed")
    return frames
