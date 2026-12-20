import unittest
from transfer import inside, aligned, cup_ready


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
