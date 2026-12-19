"""Offline regression tests. No sockets, model calls, or display required."""

import unittest
from types import SimpleNamespace

import numpy as np

from kitchen import build, mj, program
from measure import score
from native import guard
from probe import run as lift
from trials import trial


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nominal = trial()

    def test_simulator_only(self):
        arm = SimpleNamespace(
            arm="arm",
            fault=None,
            active_trip=None,
            interlocks=[],
            measured_joints=[0.0] * 5,
        )
        state = SimpleNamespace(robot="so101-mujoco", arms=[arm])
        self.assertIs(guard(state), arm)
        for robot, arms in [
            ("so101", [arm]),
            ("so101-mujoco", []),
            ("so101-mujoco", [arm, arm]),
        ]:
            with self.assertRaises(RuntimeError):
                guard(SimpleNamespace(robot=robot, arms=arms))
        arm.active_trip = True
        with self.assertRaises(RuntimeError):
            guard(state)

    def test_no_scripted_prop_motion(self):
        m, d = build(filling_dx=0.03)
        self.assertEqual(m.neq, 0)
        self.assertEqual(m.nu, 6)
        self.assertEqual(m.joint("free_filling").type[0], mj.mjtJoint.mjJNT_FREE)
        for name in ("filling", "spine", "flap", "pull"):
            self.assertEqual(m.body_gravcomp[m.body(name).id], 0)
        for i in range(m.nu):
            self.assertTrue(m.joint(m.actuator_trnid[i, 0]).name.startswith("arm_"))
        lo, hi = m.actuator_ctrlrange.T
        for _, _, q, g in program(m):
            self.assertTrue(np.all(lo <= np.r_[q, g]) and np.all(np.r_[q, g] <= hi))
        d.ctrl[:5] = d.qpos[-6:-1] = next(program(m))[2]
        for _ in range(2000):
            mj.mj_step(m, d)
        self.assertLess(abs(sum(d.qpos[:2])), 0.01)
        self.assertAlmostEqual(d.geom("rice").xpos[0], 0.304, places=4)

    def test_free_tab(self):
        m, _ = build(probe=True)
        self.assertEqual(lift(m, 0.009, 0.009)[1], 0)
        self.assertGreater(lift(m, 0.010, 0.010)[1], 0.04)

    def test_roll_and_fold(self):
        stats = score(self.nominal)
        self.assertTrue(stats["passed"], stats)
        self.assertLess(stats["pre_grasp_delta_x_mm"], -25)
        self.assertGreater(stats["longest_bilateral_s"], 4)
        self.assertGreater(stats["final_800ms_min_clearance_mm"], 50)

    def test_misaligned_grasp(self):
        stats = score(trial(-6))
        self.assertTrue(stats["tests"]["rolled_first"])
        self.assertFalse(stats["passed"])
        self.assertFalse(stats["tests"]["held_through_fold"])
        self.assertLess(stats["longest_bilateral_s"], 1)

    def test_late_regrasp_fails(self):
        rows = [r if sum(r["deg"]) > 40 else r | {"fixed": False} for r in self.nominal]
        stats = score(rows)
        self.assertTrue(stats["tests"]["folded"])
        self.assertFalse(stats["passed"])

    def test_no_hinge_clearance(self):
        stats = score(trial(gap=0))
        self.assertGreater(stats["longest_bilateral_s"], 1)
        self.assertFalse(stats["passed"])

    def test_incomplete_or_false_success(self):
        with self.assertRaises(ValueError):
            score(self.nominal[::4])
        for change in (
            {"moving": False},
            {"jaw_N": [0.0, 0.0]},
            {"lid": False},
            {"push": False},
        ):
            self.assertFalse(score([r | change for r in self.nominal])["passed"])
        tail = self.nominal[:-1] + [
            self.nominal[-1] | {"hand": self.nominal[-1]["tab"]}
        ]
        self.assertFalse(score(tail)["tests"]["released_and_stable"])


if __name__ == "__main__":
    unittest.main()
