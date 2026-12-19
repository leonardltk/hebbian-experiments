"""Faster-than-real-time simulation without the server. Run a small placement sweep."""

import argparse
import json

import numpy as np

from kitchen import ROOT, build, mj, program
from measure import sample, score


def step(m, d, plan):
    # Set the initial arm pose once. All subsequent motion uses servo targets.
    d.ctrl[:] = d.qpos[-6:] = np.r_[plan[0][2], 0.0]
    for phase, secs, goal, g in plan:
        a = d.ctrl.copy()
        target = np.r_[goal, g]
        n = round(secs / m.opt.timestep)
        for i in range(n):
            u = min(1, (i + 1) / (0.66 * n))
            d.ctrl[:] = a + (target - a) * (u * u * (3 - 2 * u))
            mj.mj_step(m, d)
            yield d, phase, i == n - 1


def trial(offset=0.0, dx=0.0, gap=0.004):
    m, d = build(filling_dx=0.030 + dx / 1000, gap=gap)
    plan = list(program(m, offset))
    return [sample(m, d) for i, (d, _, _) in enumerate(step(m, d, plan)) if i % 10 == 9]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    cases = [(0, 0, 0.004), (-6, 0, 0.004)]
    if args.sweep:
        cases += [(off, 0, 0.004) for off in [-2, -1, -0.5, 0.5, 1, 2, 6]]
        cases += [(0, dx, 0.004) for dx in [-4, -2, 2, 4]]
        cases += [(0, 0, 0.0)]
    results = []
    for offset, dx, gap in cases:
        rows = trial(offset, dx, gap)
        result = score(rows)
        results.append(
            dict(
                offset_error_mm=offset,
                filling_error_mm=dx,
                hinge_gap_mm=1000 * gap,
                **result,
            )
        )
        print(
            f"{'PASS' if result['passed'] else 'FAIL'}   grip {offset:+4} mm   filling {dx:+3} mm   gap {gap * 1000:1.0f} mm   held {result['longest_bilateral_s']:4.2f} s   bend {result['bend_deg']:6.1f}°"
        )
    if args.sweep:
        dest = ROOT / "artifacts" / "sweep.json"
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(json.dumps(results, indent=2) + "\n")
    if not results[0]["passed"] or results[1]["passed"]:
        raise SystemExit("Unexpected nominal or negative-control result")


if __name__ == "__main__":
    main()
