"""Cup 2 practice regression tests. No simulator or API connection needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import intent
import learning
import server


class PracticeTests(IsolatedAsyncioTestCase):
    def test_practice_is_bounded_and_standalone(self):
        step = dict(operation="practice", target="far_cup", value=5, speed=3)
        world = dict(pill_location="unconfirmed")
        self.assertEqual(intent.validate(dict(ack="", steps=[step]), world), [step])
        for steps in [[step, step], [dict(step, value=6)], [dict(step, target="cup")]]:
            with self.assertRaises(ValueError):
                intent.validate(dict(ack="", steps=steps), world)

    def test_previous_misses_can_move_release_past_75_percent(self):
        scene = dict(pill=[0.26, -0.09, 0.2], far_cup=[0.055, 0.7, 0])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "shots.jsonl"
            args = (path, scene, "far_cup", [0.4], [-1.78])
            first = learning.plan(*args, 0)
            for _ in range(3):
                shot = learning.plan(*args, 0)
                final = dict(
                    release=dict(stamp=shot["stamp"]),
                    pill=[0.2, 0.5, 0],
                    flight=[[0.24, 0.49, 0.13], [0.23, 0.51, 0.09]],
                )
                learning.record(path, shot, final, False)
            learned = learning.plan(*args, 0)
            self.assertEqual(learned["n"], 4)
            self.assertGreater(learned["percent"], 75)
            self.assertLessEqual(learned["percent"], 90)
            self.assertGreater(learned["speed"], first["speed"])
            self.assertEqual(learning.plan(*args, 50)["percent"], 50)

    async def test_reset_between_misses_then_stop_on_hit(self):
        events = []

        async def toss(*args):
            events.append("throw")
            return dict(completed=True, tracked=True, target_hit=len(events) == 3)

        async def reset(retrying):
            self.assertTrue(retrying)
            events.append("reset")
            return True

        with (
            patch.object(server.transfer, "toss", toss),
            patch.object(server, "reset_scene", reset),
            patch.object(server, "say"),
            patch.dict(server.state),
        ):
            result = await server.practice("far_cup", 0, 3, 5)
        self.assertEqual(events, ["throw", "reset", "throw"])
        self.assertTrue(result["target_hit"])
        self.assertEqual(len(result["attempts"]), 2)
