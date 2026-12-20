import unittest
from server import plan, TOOL
from voice import speech, config


class VoiceTests(unittest.TestCase):
    def test_ignore_empty_turns(self):
        for value in (None, "", "   ", "…", "?!"):
            self.assertEqual(speech(value), "")
        for value in ("Stop", "停", "50"):
            self.assertEqual(speech(value), value)

    def test_no_automatic_interruptions(self):
        vad = config(TOOL)["audio"]["input"]["turn_detection"]
        self.assertFalse(vad["create_response"])
        self.assertFalse(vad["interrupt_response"])
        self.assertGreater(vad["threshold"], 0.5)


class MotionTests(unittest.TestCase):
    def test_wave(self):
        steps = plan("wave", 0, 2, [0] * 5)
        self.assertEqual(
            [s.goal.joints[0] for s in steps], [0.34, -0.34, 0.34, -0.34, 0]
        )
        self.assertTrue(all(s.max_joint_speed == 1 for s in steps))

    def test_limits(self):
        for args in [
            ("pan", 36, 2),
            ("grip", 101, 2),
            ("wave", 0, 4),
            ("run", 0, 1),
            ("lift", True, 1),
            ("roll", 30, 1),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(*args, [1.8] * 5)

    def test_observe(self):
        self.assertEqual(plan("observe", 0, 2, [0] * 5), [])

    def test_grip(self):
        self.assertEqual(plan("grip", 50, 2, [0] * 5)[0].gripper_opening, 0.5)


if __name__ == "__main__":
    unittest.main()
