"""Offline tests. Never starts a server or connects to an existing one."""

import itertools
import json
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from orders import MENU, ROOT, listen, parse
from plate import assess, guard
from recipe import HOME, sweep


class Grammar(unittest.TestCase):
    def test_every_distinct_list(self):
        for count in range(1, 4):
            for order in itertools.permutations(MENU, count):
                self.assertEqual(parse(" and ".join(order)).items, order)

    def test_typed_fallback(self):
        self.assertEqual(
            parse("Please salad with CARROT, tomato.").items, ("carrot", "tomato")
        )
        t = parse("salad with cucumber and tomato without carrot please")
        self.assertEqual(t.excluded, ("carrot",))
        self.assertEqual(t.items, ("cucumber", "tomato"))

    def test_clarifications_never_preserve_partial_orders(self):
        for text in [
            "cucumber or carrot",
            "tomato without tomato",
            "tomato and onion",
            "tomato and",
            "without tomato",
            "tomato and tomato",
            "salad",
            "",
            "tomato without cucumber and carrot",
            "tomato?",
            "no tomato",
            "tomato cucumber",
            "two cucumber",
            "tomato, or carrot",
            "carrot " * 30,
        ]:
            with self.subTest(text=text):
                result = parse(text)
                self.assertTrue(result.clarify)
                self.assertFalse(result.items)


class Audio(unittest.TestCase):
    def test_held_out_orders(self):
        for name, text in [
            ("garden", "tomato and cucumber please"),
            ("sunset", "carrot without tomato"),
            ("choice", "cucumber or carrot"),
            ("trio", "carrot and tomato and cucumber"),
        ]:
            with self.subTest(name=name):
                order, scores = listen(ROOT / "samples/orders" / (name + ".wav"))
                self.assertEqual(order.transcript, text)
                self.assertEqual(bool(order.clarify), name == "choice")
                self.assertTrue(all(s["distance"] > 0.01 for s in scores))

    def test_signal_is_used(self):
        # Different content under the same misleading filename. No transcript hints.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p = Path(tmp) / "garden.wav"
            for name in ("carrot", "cucumber"):
                with wave.open(str(ROOT / "samples/ref" / (name + ".wav"))) as f:
                    pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
                self.sound(p, pcm // 2)
                self.assertEqual(listen(p)[0].items, (name,))

    def test_invalid_silent_and_noise(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p = Path(tmp) / "tomato.wav"
            p.write_bytes(b"not an audio container")
            self.assertTrue(listen(p)[0].clarify)
            for pcm in [
                np.zeros(5000),
                np.random.default_rng(345).integers(-800, 801, 6000),
                np.zeros(16001 * 10),
            ]:
                self.sound(p, pcm)
                self.assertTrue(listen(p)[0].clarify)

    @staticmethod
    def sound(path, pcm):
        with wave.open(str(path), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(pcm.astype("<i2").tobytes())


class Evidence(unittest.TestCase):
    def evaluate(self, name, alter):
        original = ROOT / "artifacts" / name
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            out = Path(tmp)
            events = (original / "events.jsonl").read_text()
            (out / "events.jsonl").write_text(events)
            rows = [
                json.loads(line)
                for line in (original / "trace.jsonl").read_text().splitlines()
            ]
            ticket = listen(ROOT / "samples/orders" / (name + ".wav"))[0]
            self.assertTrue(assess(ticket, original)["ok"])
            alter(rows)
            (out / "trace.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            self.assertFalse(assess(ticket, out)["ok"])

    def test_missing_paddle_contact(self):
        def edit(rows):
            for row in rows:
                row["hits"] = []

        self.evaluate("sunset", edit)

    def test_accidental_move_then_return(self):
        def edit(rows):
            rows[65]["xyz"]["cucumber"][0] += 0.01

        self.evaluate("sunset", edit)

    def test_unsupported_final_pose(self):
        def edit(rows):
            for row in rows[-10:]:
                row["supported"] = []

        self.evaluate("sunset", edit)

    def test_moving_arm_on_ambiguous_audio(self):
        def edit(rows):
            rows[11]["q"][-6] += 0.01

        self.evaluate("choice", edit)


class Guard(unittest.TestCase):
    def test_wrong_profile_or_arm_never_accepted(self):
        for name, arms in [
            ("so101", []),
            ("so101", [NS(arm="arm")]),
            ("so101-mujoco", [NS(arm="left")]),
            ("so101-mujoco", []),
        ]:
            with self.assertRaises(RuntimeError):
                guard(NS(robot=name, arms=arms))

    def test_feedback(self):
        args = {
            "arm": "arm",
            "mode": NS(value="holding"),
            "fault": None,
            "active_trip": None,
            "interlocks": [],
            "measured_joints": HOME,
        }
        for bad in [
            {"fault": "fault"},
            {"measured_joints": None},
            {"measured_joints": [float("nan")] * 5},
            {"active_trip": True},
            {"interlocks": ["bad"]},
            {"mode": NS(value="moving")},
            {"mode": NS(value="faulted")},
            {"measured_joints": []},
        ]:
            with self.assertRaises(RuntimeError):
                guard(NS(robot="so101-mujoco", arms=[NS(**(args | bad))]))
        self.assertEqual(guard(NS(robot="so101-mujoco", arms=[NS(**args)])).arm, "arm")

    def test_finite_calibrated_jobs(self):
        for name in MENU:
            steps = sweep(name)
            self.assertEqual(
                [s[0] for s in steps], ["approach", "lower", "plate", "lift", "park"]
            )
            self.assertEqual(steps[-1][1], HOME)
            self.assertTrue(
                all(0 < s[2] <= 1.25 and np.isfinite(s[1]).all() for s in steps)
            )


if __name__ == "__main__":
    unittest.main()
