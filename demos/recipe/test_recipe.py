"""Evidence checks, negative controls and actuator failure checks, all local."""

import ast
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import author
import bench
import isolate
from demo import CASES, HERE
from kitchen import Cook, kitchen
from pen import Pen, pen_model


class Boundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {}
        for name in ("demo", "holdout"):
            case = CASES[name]
            original = Pen(
                pen_model(), author.write(case["words"], case["writing_seed"])
            )
            cls.rows[name] = original.sense(case["sensor_seed"])

    def test_reviewed_worker(self):
        code = isolate.SOURCE.read_bytes()
        self.assertEqual(isolate.digest(code), CASES["worker_sha256"])
        imports = {
            node.names[0].name
            for node in ast.walk(ast.parse(code))
            if isinstance(node, (ast.Import, ast.ImportFrom))
        }
        self.assertEqual(imports, {"sys", "json", "math"})
        for word in ("RICE", "NORI", "TUNA", "EGG"):
            self.assertNotIn(word, code.decode())

    def test_audit_denies_open(self):
        # Probe a harmless synthetic canary with the identical worker guard installed.
        code = isolate.SOURCE.read_text().split("if __name__")[0]
        code += '\nsys.addaudithook(guard)\ntry:\n open("canary")\nexcept PermissionError as e:\n print(str(e))\n'
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            (Path(tmp) / "canary").write_text("synthetic")
            out = subprocess.check_output(
                [sys.executable, "-I", "-S", "-B", "-c", code],
                cwd=tmp,
                env={},
                timeout=5,
            )
        self.assertEqual(out, b"open\n")

    def test_swapping_motion_swaps_result_despite_decoy_labels(self):
        answers = {k: CASES[k]["words"][:] for k in self.rows}
        for key, rows in self.rows.items():
            motion = isolate.encode(rows)
            before, receipt = isolate.run(motion)
            self.assertEqual(before["words"], answers[key])
            other = "demo" if key == "holdout" else "holdout"
            with (
                patch.dict(CASES[key], words=answers[other]),
                patch.dict("os.environ", RECIPE="DECOY"),
            ):
                self.assertEqual(isolate.run(motion), (before, receipt))
                swapped, _ = isolate.run(isolate.encode(self.rows[other]))
                self.assertEqual(swapped["words"], answers[other])
                self.assertNotEqual(swapped["words"], before["words"])

    def test_no_ink_blank_shuffle_and_labels_rejected(self):
        rows = self.rows["demo"]
        shuffled = rows[:]
        random.Random(4).shuffle(shuffled)
        for bad in [
            [],
            [[x, y, 5] for x, y, z in rows],
            [[0, 0, z] for x, y, z in rows],
            shuffled,
            {"xyz": rows, "secret": "RICE"},
            [r + ["RICE"] for r in rows],
        ]:
            with self.subTest(size=len(bad)):
                result, _ = isolate.run(isolate.encode(bad))
                self.assertIn("error", result)
                self.assertNotIn("words", result)

    def test_replay_saved_measurements(self):
        for key in self.rows:
            out = HERE / "artifacts/run1" / key
            raw = (out / "motion.json").read_bytes()
            self.assertEqual(raw, isolate.encode(self.rows[key]))
            read, receipt = isolate.run(raw)
            self.assertEqual(receipt, json.loads((out / "receipt.json").read_text()))
            self.assertEqual(read, json.loads((out / "decoded.json").read_text()))
            self.assertTrue(
                all(
                    len(r) == 3 and all(type(n) is float for n in r)
                    for r in json.loads(raw)
                )
            )


class Mechanics(unittest.TestCase):
    def test_refuse_non_simulated_profile(self):
        with patch.object(bench, "PROFILE") as profile:
            profile.read_text.return_value = 'name="real"'
            with self.assertRaisesRegex(RuntimeError, "identity"):
                pen_model()

    def test_rack_rejects_unstocked_or_duplicate_before_motion(self):
        c = Cook(kitchen())
        for words in [
            ["RICE"],
            ["RICE", "NORI", "RICE"],
            ["RICE", "SOUP", "EGG"],
            ["EOG", "TUNA", "RICE"],
        ]:
            with self.assertRaises(ValueError):
                c.execute(words)
        self.assertEqual(c.steps, 0)

    def test_stack_requires_order_and_both_jaws(self):
        c = Cook(kitchen())
        self.assertEqual(c.m.neq, 0)
        self.assertEqual(c.m.nmocap, 0)
        words = CASES["holdout"]["words"]
        self.assertTrue(c.execute(words)["pass"])
        self.assertFalse(c.result(words[::-1])["pass"])
        c.both_steps[words[0]] -= 1
        self.assertFalse(c.result(words)["pass"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
