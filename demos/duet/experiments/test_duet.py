"""Offline regression tests. Uses saved simulated JPEGs, no RUA server."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from duet import ROBOT, validate
from evidence import analyze, intervals
from policies import decide, island, left_agent, read_ink

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
LARGE = ARTIFACTS / "duet03"
SMALL = ARTIFACTS / "duet02"


class GuardTest(unittest.TestCase):
    @staticmethod
    def state():
        return SimpleNamespace(
            robot=ROBOT,
            arms=[
                SimpleNamespace(
                    arm=s,
                    mode=SimpleNamespace(value="holding"),
                    fault=None,
                    active_trip=None,
                    interlocks=[],
                    measured_joints=[0.0] * 5,
                )
                for s in ("left", "right")
            ],
        )

    def test_identity(self):
        state = self.state()
        validate(state)
        state.robot = "so101"
        with self.assertRaises(RuntimeError):
            validate(state)
        state = self.state()
        state.arms.pop()
        with self.assertRaises(RuntimeError):
            validate(state)

    def test_faults_and_incomplete_feedback(self):
        for attr, bad in [
            ("fault", "bad"),
            ("active_trip", "trip"),
            ("interlocks", ["bad"]),
            ("measured_joints", [0.0] * 4),
            ("mode", SimpleNamespace(value="moving")),
        ]:
            state = self.state()
            setattr(state.arms[1], attr, bad)
            with self.assertRaises(RuntimeError):
                validate(state)

    def test_reject_cross_contact(self):
        with self.assertRaises(ValueError):
            intervals([{"cross": True}])
        with self.assertRaises(ValueError):
            intervals(
                [{"cross": False, "left": {"down": True}, "right": {"down": True}}]
            )


class PerceptionTest(unittest.TestCase):
    def test_no_wing_no_answer(self):
        blank = (LARGE / "00-right_page.jpg").read_bytes()
        self.assertEqual(decide("right", blank)["strokes"], [])

    def test_incomplete_wing_no_answer(self):
        half = (ARTIFACTS / "pen03/01-right_page.jpg").read_bytes()
        self.assertEqual(decide("right", half)["strokes"], [])

    def test_right_tracks_different_real_contours(self):
        # Fix the right artist's preferences and vary ONLY its actual camera image.
        spans = []
        for variant in (LARGE, SMALL):
            result = decide(
                "right", (variant / "01-right_page.jpg").read_bytes(), "outer"
            )
            spans.append(max(x for x, _ in result["strokes"][0]))
        self.assertGreater(spans[0] - spans[1], 10)

    def test_left_tracks_coral_spot(self):
        centers = []
        for variant in (LARGE, SMALL):
            result = decide("left", (variant / "02-left_page.jpg").read_bytes(), "wide")
            ring = np.asarray(result["strokes"][0])
            center = (ring.max(axis=0) + ring.min(axis=0)) / 2
            expected = np.asarray(result["features"]["coral_spot_mm"]) * [-1.0, 1.0]
            np.testing.assert_allclose(center, expected, atol=0.01)
            centers.append(center)
        self.assertGreater(np.linalg.norm(centers[0] - centers[1]), 18)

    def test_remove_only_coral_spot(self):
        blue, coral = read_ink("left", (LARGE / "02-left_page.jpg").read_bytes())
        self.assertTrue(left_agent(blue, coral, "wide")[2])
        contour, spot = island(coral)
        self.assertGreater(len(contour), len(spot))
        self.assertFalse(left_agent(blue, contour, "wide")[2])

    def test_change_only_right_preference(self):
        from compare_spots import compare

        measured = compare()
        self.assertGreater(measured["blue_inward_mm"], 8)
        self.assertGreater(measured["coral_inward_mm"], 8)

    def test_replay_evidence(self):
        for out in [SMALL, LARGE]:
            observed = analyze(out)
            self.assertEqual(observed, json.loads((out / "evidence.json").read_text()))
            self.assertEqual(
                json.loads((out / "parked.json").read_text()),
                {"left": "disabled", "right": "disabled"},
            )
            self.assertNotEqual(
                (out / "01-left_page.jpg").read_bytes(),
                (out / "01-right_page.jpg").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
