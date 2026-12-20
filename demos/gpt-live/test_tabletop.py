"""Run with rua/.venv/bin/python. No network or robot connection needed."""

import unittest
import math
from xml.etree import ElementTree as ET

from tabletop import environment, run, restore_objects


class TabletopTest(unittest.TestCase):
    def test_settled(self):
        mj = run.mujoco
        model = mj.MjModel.from_xml_string(
            ET.tostring(environment().getroot(), encoding="unicode")
        )
        model.opt.timestep = 0.005
        data = mj.MjData(model)
        data.qpos[::7] += 0.25
        data.qvel[:] = 1
        restore_objects(model, data)
        self.assertTrue((data.qpos == model.qpos0).all())
        self.assertFalse(data.qvel.any())
        mj.mj_step(model, data, nstep=2000)
        cap, pill, cup = [data.body(name).xpos for name in ("cap", "pill", "cup")]
        self.assertEqual(model.nq, 28)
        far = data.body("far_cup")
        self.assertLess(math.dist(far.xpos[:2], [0.055, 0.20]), 0.001)
        self.assertGreater(far.xmat[8], 0.99)
        self.assertLess(abs(far.xpos[2]), 0.002)
        self.assertLess(math.dist(cap[:2], pill[:2]), 0.017)
        self.assertTrue(0.006 < pill[2] - cap[2] < 0.012)
        self.assertGreater(math.dist(cap[:2], cup[:2]), 0.09)
        self.assertLess(abs(cup[2]), 0.002)
        self.assertGreater(data.body("cup").xmat[8], 0.99)
        # A vertical ray down the centre must reach the floor of the cup.
        import numpy as np

        depth = mj.mj_ray(
            model,
            data,
            cup + np.array([0.0, 0.0, 0.15]),
            np.array([0.0, 0.0, -1.0]),
            None,
            1,
            -1,
            np.zeros(1, dtype=np.int32),
        )
        self.assertAlmostEqual(depth, 0.147, delta=0.001)


if __name__ == "__main__":
    unittest.main()
