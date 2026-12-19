"""Offline regression checks. No server, camera access or graphics context required."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from draw import guard
from planner import HERE, TOUCH, Planner, trace_moves
from score import contact_groups, measured, physical, read, vision
from stereo import H, W, observe, segment

ROOT = HERE / "artifacts"
CASES = ("fish", "plane", "word")


class Tracking(unittest.TestCase):
    def test_blank_and_competing_markers(self):
        frame = Image.new("RGB", (2 * W, H), "white")
        self.assertIsNone(observe(frame))
        d = ImageDraw.Draw(frame)
        for x in (W // 2, W + W // 2):
            d.ellipse((x - 8, 192, x + 7, 207), fill="red")
        np.testing.assert_allclose(observe(frame), [0, 0, 0], atol=0.01)
        d.ellipse((110, 140, 128, 158), fill="red")
        self.assertIsNone(observe(frame))

    def test_hysteresis_and_travel(self):
        z = [6, 2, 1, 1.8, 2, 2.6, 4, 2, 0, 1.5, 0, 4]
        r = segment([[i, 0, h] for i, h in enumerate(z)])
        self.assertEqual(
            r["down"],
            [
                False,
                False,
                True,
                True,
                True,
                False,
                False,
                False,
                True,
                True,
                True,
                False,
            ],
        )
        self.assertEqual([s[0][0] for s in r["strokes"]], [2, 8])

    def test_single_gap_in_contact_and_flight(self):
        r = segment(
            [[0, 0, 5], [0, 0, 0], None, [4, 0, 0], [4, 0, 6], None, [15, 0, 6]]
        )
        self.assertEqual(r["interpolated"], [2, 5])
        self.assertEqual(r["strokes"], [[[0, 0], [2, 0], [4, 0]]])

    def test_reject_missing_boundary_jump_and_ambiguous_lifts(self):
        up = [1, 2, 6]
        down = [1, 2, 0]
        for seq in (
            [],
            [up, down, None, None, down, up],
            [up, down, None, up],
            [None, up],
            [down, up],
            [up, down, up],
            [up, [30, 0, 0], down, down, up],
            [up, down, None, [12, 2, 0], down, up],
            [up, down, down, down, None],
        ):
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                segment(seq)

    def test_decode_movies_in_isolation(self):
        for case in CASES:
            with self.subTest(case=case), tempfile.TemporaryDirectory(dir=HERE) as tmp:
                work = Path(tmp)
                src = ROOT / case
                shutil.copyfile(src / "blank.mp4", work / "input.mp4")
                shutil.copyfile(HERE / "stereo.py", work / "stereo.py")
                subprocess.run(
                    [sys.executable, "-IB", "stereo.py", "input.mp4", "result.json"],
                    cwd=work,
                    check=True,
                    timeout=20,
                    capture_output=True,
                )
                result = read(work, "result")
                self.assertEqual(result, read(src, "recovered"))
                v = vision(read(src, "reference"), result)
                self.assertEqual(v["false_contact"] + v["missed_contact"], 0)
                self.assertEqual(v["interpolated"], [24, 52])
                self.assertLess(v["xy_mm"]["rms"], 0.1)


class Arm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = Planner()

    def test_reject_unverified_arm(self):
        arm = SimpleNamespace(
            arm="arm",
            active_trip=None,
            interlocks=[],
            fault=None,
            mode=SimpleNamespace(value="holding"),
            sampled_unix_nano=1,
            measured_joints=[0] * 5,
        )
        state = SimpleNamespace(
            robot="so101-mujoco", arms=[arm], joint_names=self.plan.names
        )
        guard(state, self.plan.names)
        for obj, name, value in (
            (state, "robot", "other"),
            (state, "arms", []),
            (arm, "interlocks", ["blocked"]),
            (arm, "fault", "fault"),
            (arm, "active_trip", "trip"),
            (arm, "sampled_unix_nano", None),
            (arm, "mode", SimpleNamespace(value="moving")),
        ):
            saved = getattr(obj, name)
            setattr(obj, name, value)
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                guard(state, self.plan.names)
            setattr(obj, name, saved)

    def test_workspace_and_invalid_motion(self):
        for xy in ((0, 46), (78, 0), (0, np.nan)):
            with self.assertRaises(ValueError):
                self.plan.goal(xy, TOUCH)
        for strokes in ([], [[[0, 0]]], [[[0, 0], [4, 0], [15, 0]]]):
            with self.assertRaises(ValueError):
                self.plan.plan(strokes)

    def test_reversal_split_without_lift(self):
        moves = list(trace_moves([[0, 0], [1, 0], [2, 0], [1, 0]]))
        self.assertEqual([m[0] for m in moves], ["trace", "trace"])
        self.assertEqual([m[1] for m in moves], [[[1, 0], [2, 0]], [[1, 0]]])

    def test_reproduce_submitted_jobs(self):
        for case in CASES:
            folder = ROOT / case
            result = self.plan.plan(read(folder, "recovered")["strokes"])
            self.assertEqual(
                json.loads(json.dumps(result)), read(folder / "arm", "plan")
            )
            self.assertEqual(
                sum(k == "lift" for k, _, _ in result),
                read(folder, "vision")["expected_strokes"],
            )


class Evidence(unittest.TestCase):
    def test_bounce_is_not_a_bridge(self):
        rows = [
            [0, [0.23, 0, 0.02], False],
            [1, [0.23, 0, 0.014], True],
            [2, [0.23, -0.005, 0.015], False],
            [3, [0.23, -0.01, 0.014], True],
            [4, [0.23, -0.01, 0.02], False],
        ]
        groups, lifts, gaps = contact_groups(rows)
        self.assertEqual(
            (len(groups), len(groups[0]), len(lifts), len(gaps)), (1, 2, 0, 1)
        )
        p = physical({"strokes": [[[0, 0], [10, 0]]]}, rows)
        self.assertFalse(p["pass"])
        self.assertEqual(p["ink_travel_mm"], 0)
        self.assertEqual(p["target_to_ink_mm"]["max"], 5)

    def test_reject_stopped_fish(self):
        src = ROOT / "fish"
        result = physical(read(src, "reference"), measured(src / "stopped"))
        self.assertFalse(result["pass"])

    def test_rescore_contact_and_check_lifts(self):
        for case in CASES:
            with self.subTest(case=case):
                src = ROOT / case
                arm = src / "arm"
                rows = measured(arm)
                p = physical(read(src, "reference"), rows)
                self.assertTrue(p["pass"])
                self.assertEqual(p["combined_mm"], read(arm, "score")["combined_mm"])
                self.assertEqual(len(p["lifts"]), p["strokes"] - 1)
                self.assertTrue(all(lift["clearance_mm"] > 10 for lift in p["lifts"]))
                self.assertEqual(read(arm, "result")["phase"]["state"], "completed")
                self.assertEqual(read(arm, "result")["mode"], "holding")
                self.assertEqual(read(arm, "identity")["profile"], "so101-mujoco")
                self.assertEqual(len(set(read(arm, "identity")["stamps"])), 2)
                self.assertGreater(len({tuple(r[3]) for r in rows}), 100)
                for cam in ("sim_wrist", "sim_overview"):
                    with Image.open(arm / (cam + ".jpg")) as img:
                        self.assertEqual(img.size, (640, 480))
                        img.verify()


if __name__ == "__main__":
    unittest.main()
