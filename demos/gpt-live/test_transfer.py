import unittest
from transfer import inside, aligned, cup_ready, location, backwards


class PillTests(unittest.TestCase):
    def test_pickup_limits(self):
        scene = dict(
            cap=[0.245, -0.094, 0],
            pill=[0.247, -0.092, 0.0084],
            axis=[-0.919145, -0.393919, 0],
            cup=[0.251, 0.044, 0],
            upright=1.0,
        )
        self.assertTrue(aligned(scene) and cup_ready(scene))
        self.assertFalse(aligned(dict(scene, axis=[0, 1, 0])))
        self.assertFalse(aligned(dict(scene, pill=[0.251, -0.092, 0.0084])))
        self.assertFalse(cup_ready(dict(scene, upright=0.8)))

    def test_direction_and_pose(self):
        s = dict(
            held=False,
            cup_contact=True,
            upright=1.0,
            cup=[0.251, 0.044, 0],
            cap=[0.245, -0.094, 0],
            pill=[0.2624, 0.045, 0.0086],
            axis=[0.2534, -0.9673, 0],
        )
        self.assertEqual(location(s), "cup")
        path = dict(backwards(s))
        self.assertLess(path["Pinch"], path["Release"])
        self.assertIsNone(backwards(dict(s, axis=[1, 0, 0])))
        self.assertIsNone(backwards(dict(s, pill=[0.251, 0.044, 0.009])))
        self.assertEqual(location(dict(s, held=True)), "gripper")
        self.assertEqual(location(dict(s, cup_contact=False)), "unconfirmed")
        self.assertEqual(
            location(dict(s, cup_contact=False, pill=[0.2467, -0.0967, 0.0084])), "cap"
        )
        self.assertEqual(location(None), "unknown")

    def test_far_landing(self):
        from transfer import inside_far, far_ready

        scene = dict(
            far_contact=True,
            far_upright=1,
            far_cup=[0.055, 0.20, 0],
            held=False,
            pill=[0.058, 0.20, 0.0115],
        )
        self.assertTrue(far_ready(scene))
        self.assertEqual(location(scene), "far_cup")
        for change in [
            dict(far_contact=False),
            dict(held=True),
            dict(far_upright=0.6),
            dict(pill=[0.055, 0.20, 0.11]),
            dict(pill=[0.123, 0.20, 0.009]),
            dict(pill=[0.083, 0.20, 0.0115]),
        ]:
            self.assertFalse(inside_far(dict(scene, **change)))

    def test_verify(self):
        scene = dict(
            cup_contact=True,
            held=False,
            upright=1.0,
            cup=[0.251, 0.044, 0],
            pill=[0.262, 0.045, 0.0086],
        )
        self.assertTrue(inside(scene))
        for change in [
            dict(cup_contact=False),
            dict(held=True),
            dict(upright=0.5),
            dict(pill=[0.251, 0.044, 0.14]),
            dict(pill=[0.22, 0.044, 0.008]),
        ]:
            self.assertFalse(inside(dict(scene, **change)))


if __name__ == "__main__":
    unittest.main()
