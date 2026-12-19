"""Close on a loose cylinder, lift it, then open the jaws. No mat or server."""

import numpy as np

from kitchen import HAND, HANDLE, JAW, Planner, Z, build, mj


def run(m, offset=0.009, depth=0.009, tilt=0.28, close=0.0, verbose=False):
    p = Planner(m)
    d = mj.MjData(m)
    start = p.pose(HANDLE, Z + 0.044, offset=offset, depth=depth, tilt=tilt)
    q = p.pose(HANDLE, Z, offset=offset, depth=depth, tilt=tilt)
    d.ctrl[:] = d.qpos[-6:] = np.r_[start, 0.0]
    held = height = 0
    for step, (secs, goal, g) in enumerate(
        [
            (1.35, start, 0.52),
            (1, q, 0.52),
            (1, q, close),
            (1, start, close),
            (0.5, start, close),
            (0.9, start, 0.52),
        ]
    ):
        a = d.ctrl.copy()
        n = round(secs / m.opt.timestep)
        for i in range(n):
            u = min(1, (i + 1) / (0.75 * n))
            d.ctrl[:] = a + (np.r_[goal, g] - a) * (u * u * (3 - 2 * u))
            mj.mj_step(m, d)
            contacts = [
                m.body(
                    m.geom_bodyid[c.geom1 if c.geom2 == m.geom("tab").id else c.geom2]
                ).name
                for c in d.contact
                if m.geom("tab").id in c.geom and c.dist <= 0
            ]
            tab = d.geom("tab").xpos.copy()
            if set(JAW) <= set(contacts):
                held += 1
                height = max(height, tab[2] - Z)
            if verbose and (i % 100 == 99 or i == n - 1):
                print(
                    f"{d.time:4.2f}",
                    "grip",
                    round(d.qpos[-1], 4),
                    "hand",
                    np.round(1000 * d.body(HAND).xpos, 1),
                    "tab",
                    np.round(1000 * tab, 1),
                    set(contacts),
                )
    if verbose:
        print(
            "test",
            offset,
            depth,
            tilt,
            close,
            "bilateral_s",
            round(held * m.opt.timestep, 3),
            "peak_lift_mm",
            round(1000 * height, 2),
            "end",
            tab.round(4),
        )
    return held * m.opt.timestep, height


if __name__ == "__main__":
    m, _ = build(probe=True)
    run(m, verbose=True)
    for off in [0.009, 0.010, 0.011, 0.012]:
        for deep in [0.007, 0.010, 0.012]:
            duration, height = run(m, off, deep)
            print(
                f"offset {off * 1000:.0f} mm   depth {deep * 1000:.0f} mm   held {duration:.3f} s   peak lift {1000 * height:.2f} mm"
            )
