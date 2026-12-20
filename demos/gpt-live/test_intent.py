import unittest
from unittest.mock import patch, AsyncMock
import server
from intent import validate


def step(op, target, value=0):
    return dict(operation=op, target=target, value=value, speed=2)


def plan(*steps):
    return dict(ack="", steps=list(steps))


WORLD = dict(pill_location="cap", degrees=[0, -47, 18, 26, 0])


class Goals(unittest.IsolatedAsyncioTestCase):
    def test_hold_place(self):
        valid = plan(
            step("hold", "pill"),
            step("pause", "seconds", 1),
            step("place", "cup"),
            step("gesture", "nod"),
        )
        self.assertEqual(validate(valid, WORLD), valid["steps"])
        for op in [
            step("gesture", "wave"),
            step("opening", "gripper", 100),
            step("adjust", "pan", 2),
        ]:
            with self.assertRaises(ValueError):
                validate(plan(step("hold", "pill"), op), WORLD)

    def test_moving_release(self):
        for target in ("across", "cup"):
            args = plan(step("hold", "pill"), step("toss", target, 50))
            self.assertEqual(validate(args, WORLD), args["steps"])
        for bad in [
            step("toss", "cap"),
            step("toss", "cup", 99),
            step("toss", "drawer"),
        ]:
            with self.assertRaises(ValueError):
                validate(plan(bad), WORLD)
        with self.assertRaises(ValueError):
            validate(plan(step("toss", "cup"), step("place", "cap")), WORLD)

    def test_pass_through(self):
        from transfer import HIGH, CUP_HIGH, swing

        for start, target in [(HIGH, "cup"), (CUP_HIGH, "cap")]:
            move = swing(start, target, 50, 2)
            (point,) = move.waypoints
            self.assertAlmostEqual(
                point.at.joints[0], (start[0] + move.goal.joints[0]) / 2
            )
            self.assertGreater(point.gripper_opening, 0)
            self.assertEqual(move.goal.joints[1:], start[1:])

    def test_far_throw(self):
        from transfer import swing, HIGH

        args = plan(step("toss", "far_cup"))
        self.assertEqual(validate(args, WORLD), args["steps"])
        with self.assertRaises(ValueError):
            validate(plan(step("place", "far_cup")), WORLD)
        fast = swing(HIGH, "far_cup", 63, 3)
        self.assertGreater(
            fast.max_joint_speed, swing(HIGH, "cup", 50, 3).max_joint_speed
        )
        self.assertLess(fast.goal.joints[0], fast.waypoints[0].at.joints[0])
        self.assertGreater(fast.waypoints[0].gripper_opening, 0)

    async def test_timeout_after_throw(self):
        from types import SimpleNamespace as NS

        reply = NS(
            status="completed",
            output=[
                NS(type="function_call", name="simulate", arguments="{}", call_id="1")
            ],
        )
        fake = NS(responses=NS(create=AsyncMock(side_effect=[reply, TimeoutError()])))
        result = dict(
            completed=True, finished=[dict(operation="toss", landing="far_cup")]
        )
        with (
            patch.object(server, "ai", fake, create=True),
            patch.object(server, "world", return_value=WORLD),
            patch.object(server, "history", []),
            patch.object(server, "state", dict(messages=[])),
            patch.object(server, "run_plan", return_value=result) as motion,
            patch.object(server, "identity") as identity,
        ):
            await server.chat("Throw to cup 2")
            motion.assert_awaited_once()
            identity.assert_not_called()
            self.assertIn("landed in cup 2", server.state["messages"][-1][1])

    def test_bounds(self):
        for bad in [
            step("hold", "cap"),
            step("angle", "bend", 99),
            step("pause", "seconds", 11),
            step("opening", "gripper", True),
            step("adjust", "pan", -40),
        ]:
            with self.assertRaises(ValueError):
                validate(plan(bad), WORLD)
        with self.assertRaises(ValueError):
            validate(plan(*[step("gesture", "nod")] * 13), WORLD)
        with self.assertRaises(ValueError):
            validate(plan(step("angle", "bend", 85), step("adjust", "bend", 20)), WORLD)

    async def test_no_partial_motion_for_invalid_request(self):
        with (
            patch.object(server, "world", return_value=WORLD),
            patch.object(server, "check", new_callable=AsyncMock) as check,
        ):
            result = await server.run_plan(
                plan(step("gesture", "wave"), step("place", "drawer"))
            )
            self.assertFalse(result["completed"])
            check.assert_not_awaited()

    async def test_no_motion_after_failure(self):
        with (
            patch.object(server, "world", return_value=WORLD),
            patch.object(server, "check", new_callable=AsyncMock),
            patch.object(server, "read", return_value={}),
            patch.object(server, "execute", return_value={"completed": False}) as move,
        ):
            result = await server.run_plan(
                plan(step("gesture", "nod"), step("gesture", "wave"))
            )
            self.assertEqual(result["failed_step"], 1)
            self.assertEqual(move.await_count, 1)


if __name__ == "__main__":
    unittest.main()
