"""Offline verification. These tests never connect to a server or issue motion."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from movement import JOINTS, ORIGIN, SPAN, plan, project, yz_from_pixels
from ribbon import GREEN, ribbon
from run_sim import HERE, PORT, URL, VIEWER_PORT, action, audit, configure
from score import crossings, timing, tool_positions
from video import FPS, MARKER, H, W, center, frames, point, synthesize, track


class Detection(unittest.TestCase):
    def test_codec_and_detector(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            clip = Path(folder) / "test.mp4"
            synthesize(clip)
            raw = frames(clip)
            self.assertEqual(raw.shape, (360, H, W, 3))
            xy, good, _ = track(raw, MARKER)
            self.assertTrue(good.all())
            expected = np.array([point(i / FPS) for i in range(len(raw))])
            error = np.linalg.norm(xy - expected, axis=1).max()
            self.assertLess(error, 1)
            print(f"Maximum compressed marker error {error:.3f} px.")

    def test_letterbox_and_24hz_input(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            clip = Path(folder) / "test.mp4"
            ribbon(clip)
            raw = frames(clip)
            xy, good, smoothed = track(raw, "#" + GREEN)
            self.assertEqual(good.sum(), 240)
            self.assertTrue(np.allclose(xy[0], [514, 177], atol=2))
            t, _, knots, q = plan(smoothed)
            self.assertAlmostEqual(t[-1], 239 / 30)
            self.assertEqual(len(knots), len(q))
            self.assertLess(knots[-1], 8)
            self.assertGreater(knots[-1], 7.8)

    def test_short_gaps_and_rejections(self):
        raw = np.zeros((100, 30, 180, 3), dtype=np.uint8)
        for i, row in enumerate(raw):
            row[6:16, i + 10 : i + 20, :] = list(bytes.fromhex(MARKER))
        raw[40:43] = 0
        xy, good, _ = track(raw, MARKER)
        self.assertEqual(good.sum(), 97)
        self.assertEqual(xy[41, 0], 55.5)
        raw[43] = 0
        with self.assertRaisesRegex(ValueError, "gap"):
            track(raw, MARKER)
        with self.assertRaises(ValueError):
            track(raw, GREEN)
        with self.assertRaisesRegex(ValueError, "movement"):
            track(np.repeat(raw[:1], 100, axis=0), MARKER)
        with self.assertRaisesRegex(ValueError, "jumps"):
            track(np.concatenate([raw[:10], raw[80:]]), MARKER)

    def test_multiple_markers(self):
        frame = np.zeros((40, 300, 3), dtype=np.uint8)
        frame[10:20, 10:20] = [255, 0, 0]
        frame[10:20, 250:260] = [255, 0, 0]
        self.assertTrue(np.isnan(center(frame, [255, 0, 0])).all())

    def test_local_only(self):
        for path in ("https://example.invalid/a.mp4", "/dev/null", "dance.sh"):
            with self.assertRaises(ValueError):
                frames(Path(path))


class Constraints(unittest.TestCase):
    def test_workspace_and_fk(self):
        points = np.array([[0, 0], [W, 0], [0, H], [W, H], [W / 2, H / 2]])
        yz = yz_from_pixels(points)
        np.testing.assert_allclose(yz[-1], ORIGIN)
        np.testing.assert_allclose(np.ptp(yz, axis=0), SPAN * 2)
        q = project(yz)
        np.testing.assert_allclose(tool_positions(q)[:, 1:], yz, atol=0.00001)

    def test_reversal_has_through_motion(self):
        u = np.linspace(0, 2 * np.pi, 240)
        _, _, knots, q = plan(np.c_[np.full(len(u), 320), 240 + 130 * np.cos(u)])
        move = action(knots, q)
        self.assertEqual(len(move.waypoints), len(knots) - 2)
        self.assertTrue((np.diff(knots) > 0).all())
        d = np.diff(q, axis=0)
        self.assertTrue(np.all(np.any(d[1:] * d[:-1] > 0, axis=1)))
        self.assertLessEqual(move.max_joint_speed, 1.25)

    def test_config_has_only_sim(self):
        self.assertEqual(
            (URL, PORT, VIEWER_PORT), ("http://127.0.0.1:19122", 19122, 19222)
        )
        with tempfile.TemporaryDirectory(dir=HERE) as f:
            cmd = configure(Path(f))
            self.assertIn("--local-only-no-remote-cameras", cmd)
            provision = json.loads((Path(f) / "controllers/main.json").read_text())[
                "provisioning"
            ]
            self.assertEqual(provision["deployment"], {"mode": "simulator"})
            self.assertEqual(list(provision["arms"]), ["arm"])

    def test_refuse_hardware_and_busy_or_faulted_arm(self):
        arm = SimpleNamespace(
            arm="arm",
            mode=SimpleNamespace(value="disabled"),
            fault=None,
            active_trip=None,
            interlocks=[],
            tool=True,
            sampled_unix_nano=1,
            measured_joints=[0.0] * 5,
        )
        state = SimpleNamespace(robot="so101-mujoco", arms=[arm], joint_names=JOINTS)
        self.assertIs(audit(state, ready=True), arm)
        for obj, key, value in [
            (state, "robot", "so101"),
            (arm, "arm", "right"),
            (state, "joint_names", JOINTS[::-1]),
            (arm, "active_trip", "overload"),
            (arm, "fault", "bad"),
            (arm, "interlocks", ["disconnected"]),
            (arm.mode, "value", "moving"),
            (arm, "sampled_unix_nano", None),
            (arm, "measured_joints", [np.nan] * 5),
        ]:
            previous = getattr(obj, key)
            setattr(obj, key, value)
            with self.assertRaises(RuntimeError):
                audit(state, ready=True)
            setattr(obj, key, previous)


class Metrics(unittest.TestCase):
    def test_known_delay_and_unmatched_events(self):
        t = np.arange(0, 4, 0.01)
        y = 0.06 * np.sin(np.pi * (t - 0.5))
        zero = np.zeros_like(t)
        events = timing(t, np.c_[y, zero], t + 0.13, np.c_[y, zero])
        self.assertEqual(len(events), 4)
        np.testing.assert_allclose([e["error_ms"] for e in events], 130)
        unmatched = timing(t, np.c_[y, zero], t, np.c_[zero, zero])
        self.assertEqual(len(unmatched), 4)
        self.assertTrue(all(e["measured_s"] is None for e in unmatched))

    def test_deadband(self):
        actual = crossings(
            np.arange(7),
            np.array([-1, -0.001, 0.001, -0.001, 0.001, 0.02, 0.8]),
            0,
            0.01,
        )
        self.assertEqual(actual, [(3.5, 1)])


if __name__ == "__main__":
    unittest.main()
