"""Private RUA simulator. No externally supplied URL, profile, or transport."""

import asyncio, json, os, socket, subprocess, sys, threading, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import tabletop
import flight
from coach import Rejected, validate
from hebbian_rua.client.contract.server_api import (
    JobCompilationRejected,
    PreparationFailure,
    AdmissionFailure,
)
import sim_plant as plant
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    Job,
    JobStep,
    JobMove,
    JobWaypoint,
    JobJointsGoal,
)

sys.path.insert(0, str(tabletop.FIXTURE.parents[2] / "experiments"))
import simulator


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def controller(root, hz=50, *, sweep=False):
    root = Path(root).resolve()
    work = root / "run"
    work.mkdir()
    addr = f"127.0.0.1:{port()}"
    if type(hz) is not int or hz not in flight.RATES:
        raise ValueError("Unsupported simulation control rate")
    opts = simulator.configure(root)
    cfg_path = root / "controllers/main.json"
    config = json.loads(cfg_path.read_text())
    profile = config["provisioning"]["arms"]["arm"]
    if hz != 50:
        # The temporary simulation inherits the complete stock robot profile.
        # Vary only its 50 Hz default. Never edit the installed profile.
        (root / "server.json").write_text(json.dumps({"files_directory": str(root)}))
        (root / "sim-rate.toml").write_text(
            (simulator.RUA / simulator.PROFILE).read_text()
            + f"\n[control]\nfrequency_hertz = {hz}\n"
        )
        profile["profile"] = "sim-rate.toml"
    if sweep:
        profile["base_pose"] = flight.SWEEP_MOUNT
    if sweep or hz != 50:
        cfg_path.write_text(json.dumps(config))
    cmd = [
        simulator.SERVER,
        "serve",
        *opts,
        "--work-directory",
        work,
        "--http-address",
        addr,
        "--media-address",
        f"127.0.0.1:{port()}",
    ]
    env = {
        k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TMPDIR") if k in os.environ
    }
    env["PYTHON_DOTENV_DISABLED"] = "1"
    process = subprocess.Popen(cmd, env=env, stdout=sys.stderr)
    try:
        for _ in range(200):
            simulator.alive(process)
            if (work / "arm.plant.sock").is_socket():
                break
            time.sleep(0.05)
        cfg = json.loads((work / "arm.json").read_text())
        if (
            cfg.get("frequency_hertz") != hz
            or (
                sweep
                and (
                    (cfg["lower_limits"][0], cfg["upper_limits"][0])
                    != flight.PAN_LIMITS
                    or cfg.get("base_pose") != flight.SWEEP_MOUNT
                )
            )
            or cfg.get("max_joint_speed") != flight.MAX_SPEED
            or cfg["motion"].get("acceleration_limit") != flight.MAX_ACCELERATION
            or cfg["motion"].get("jerk_limit") != flight.MAX_JERK
            or cfg.get("joint_effort_limits") != [80] * 5
            or cfg["server"]["robot"] != "so101-mujoco"
            or cfg.get("tracking_following_lag_seconds") != 0.11
            or cfg.get("tracking_static_margin_radians") != 0.1
            or cfg.get("driven_joints")
            != "shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll gripper".split()
            or not cfg.get("self_collision")
            or not cfg.get("surface_guard")
            or not cfg.get("sim_plant")
            or json.loads((work / ".simulator-arms.json").read_text()) != ["arm"]
        ):
            raise RuntimeError("Unexpected simulator identity, limits or frequency")
        yield work, "http://" + addr, process
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def build_job(start, motion, limits):
    if np.shape(start) != (6,):
        raise ValueError("Expected five arm joints and jaw angle, not full scene state")
    validate(motion, limits)
    if abs(np.degrees(start[2]) - flight.GRASP[2] + motion["rest_tilt_deg"]) > 0.1:
        raise Rejected("Stationary elbow does not match the requested tilt")
    # Neither the planner nor GPT can command a swing of the other axes.
    # Use the same microradian precision as the RUA job round trip.
    end = np.array(start[:5], dtype=float).round(6)
    end[3] = motion["wrist_goal"]
    return release_job(start, end, motion["release_fraction"], motion["opening"])


def trial_job(start, mode, limits, trigger_pct=None, *, tracked=False, reach=0):
    spec = flight.MODES[mode]
    if np.shape(start) != (6,) or not np.allclose(
        start[:5],
        flight.drop_pose(reach) if mode == "drop" else np.radians(spec.rest),
        atol=0.002,
    ):
        raise Rejected("Wrong trial start")
    goal = np.asarray(start[:5]) + np.asarray(spec.travel)
    if mode == "drop":
        if (
            tuple(limits[0]) != flight.PAN_LIMITS
            or abs(start[0] - flight.PAN_LIMITS[0]) > 1e-6
        ):
            raise Rejected("Expected the native minimum pan at A")
        goal[0] = limits[0, 1]
    for q in (start[:5], goal):
        if (
            not np.isfinite(q).all()
            or np.any(q < limits[:, 0])
            or np.any(q > limits[:, 1])
        ):
            raise Rejected("Preset outside RUA joint limits")
    fraction = spec.release
    if trigger_pct is not None:
        if mode != "drop" or not flight.valid_trigger(trigger_pct):
            raise Rejected("Invalid pan opening waypoint")
        fraction = trigger_pct / 100
    job = release_job(start, goal, fraction, spec.opening)
    if tracked:
        if mode != "drop":
            raise Rejected("Tracking is only available for pan drops")
        # A position-only follow-through point lets the continuous planner
        # track later jaw waypoints without relaxing feedback or speed limits.
        follow = start[:5] + (fraction + 0.25) * (goal - start[:5])
        if not start[0] < follow[0] < goal[0]:
            raise Rejected("Invalid follow-through")
        job.steps[0].arms["arm"].waypoints.append(
            JobWaypoint(at=JobJointsGoal(joints=follow.round(6).tolist()))
        )
    return job


def release_job(start, end, fraction, opening):
    release = np.asarray(start[:5]) + fraction * (end - np.asarray(start[:5]))
    move = JobMove(
        goal=JobJointsGoal(joints=end.round(6).tolist()),
        max_joint_speed=flight.MAX_SPEED,
        max_joint_acceleration=flight.MAX_ACCELERATION,
        max_joint_jerk=flight.MAX_JERK,
        waypoints=[
            JobWaypoint(
                at=JobJointsGoal(joints=release.round(6).tolist()),
                gripper_opening=opening,
            )
        ],
    )
    return Job(steps=[JobStep(arms={"arm": move})])


class Trial:
    def __init__(self, arena, work, url, process):
        self.arena = arena
        self.process = process
        self.url = url
        self.work = work
        self.samples = []
        self.powered = False
        self.hz = json.loads((work / "arm.json").read_text())["frequency_hertz"]
        self.substeps = round(1 / (self.hz * arena.m.opt.timestep))
        if (
            self.substeps < 1
            or abs(self.substeps * self.hz * arena.m.opt.timestep - 1) > 1e-9
        ):
            raise ValueError(
                "Controller must advance an integral number of physics steps"
            )
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        a = self.arena
        m, d = a.m, a.d
        r = tabletop.run
        cfg = a.cfg["arm"]
        names = [r.scene_name("arm", n) for n in cfg.server.joint_names]
        grip = r.scene_name("arm", "gripper")
        arm = plant.PlantArm(
            joint_names=names,
            controller_joint_names=cfg.driven_joints,
            actuator_names=names,
            gripper_joint=grip,
            gripper_actuator=grip,
            reported_load_percent_per_radian_of_lead=cfg.reported_load_percent_per_radian_of_lead,
            effort_per_newton_metre=cfg.simulation_model.effort_per_newton_metre(
                r.MujocoSettings().rated_actuator_force
            ),
            command_delay_seconds=r.command_delay_seconds(m, "arm"),
        )
        a.reset()
        with plant.PlantConnection.connect(self.work, "arm") as transport:
            conn = plant._open(m, d, "arm", arm, transport)
            now = 0.0
            while True:
                try:
                    step = transport.read_step()
                except (plant.PlantDisconnected, ConnectionResetError, BrokenPipeError):
                    return
                if not step.powered:
                    if self.powered:
                        a.reset()
                    conn.pending.clear()
                    conn.latest_targets = None
                    self.powered = False
                else:
                    if not self.powered:
                        self.samples = []
                        self.powered = True
                    if abs(step.seconds - 1 / self.hz) > 1e-6:
                        raise RuntimeError(
                            f"Unexpected control interval {step.seconds}"
                        )
                    plant._apply(d, conn, step, now)
                    for _ in range(self.substeps):
                        plant._deliver(d, conn, now)
                        r.mujoco.mj_step(m, d)
                        now += m.opt.timestep
                        self.samples.append(
                            (
                                d.time,
                                d.qpos.copy(),
                                d.qvel.copy(),
                                a.contacts(),
                                d.xmat[a.cup, 8],
                                d.ctrl.copy(),
                            )
                        )
                transport.send_state(plant._state(d, conn))

    async def state(self):
        simulator.alive(self.process)
        state = await self.client.state()
        if (
            state.robot != "so101-mujoco"
            or [a.arm for a in state.arms] != ["arm"]
            or not self.thread.is_alive()
        ):
            raise RuntimeError("Simulation disconnected")
        return state.arms[0]

    async def run(self, job):
        a = await self.state()
        if (
            a.mode.value != "disabled"
            or max(abs(self.arena.rest[-6:-1] - a.measured_joints)) > 0.002
        ):
            raise RuntimeError("Reset not confirmed")
        compilation = await self.client.compile_job(job)
        if isinstance(compilation, JobCompilationRejected):
            raise Rejected(compilation.model_dump_json(exclude_none=True)[:1200])
        a = await self.state()
        if not (await self.arm.enable(expected_revision=a.revision)).completed:
            raise RuntimeError("Enable failed")
        await asyncio.sleep(0.12)
        a = await self.state()
        t, q, v, contacts, _, _ = self.samples[-1]
        if not self.arena.pads <= contacts or max(abs(v[-6:])) > 0.01:
            raise RuntimeError(f"Lost grasp {contacts} {v[-6:]}")
        run = await self.arm.run_job(
            [job.steps[0].arms["arm"]],
            purpose="Simulated Cup 2 training",
            expected_revision=a.revision,
        )
        await asyncio.sleep(0.38)
        samples = self.samples.copy()
        a = await self.state()
        if not (
            await self.arm.disable(immediately=True, expected_revision=a.revision)
        ).completed:
            raise RuntimeError("Disable failed")
        await asyncio.sleep(0.10)
        failure = getattr(run.phase, "failure", None)
        if (
            isinstance(failure, (PreparationFailure, AdmissionFailure))
            and failure.step == 0
        ):
            if any(
                max(abs(s[1][-6:-1] - samples[0][1][-6:-1])) > 0.002 for s in samples
            ):
                raise RuntimeError("Unexpected motion before rejection")
            raise Rejected(failure.model_dump_json(exclude_none=True)[:1200])
        return samples, run

    async def session(self, fn):
        async with RuaClient(self.url) as client:
            self.client = client
            self.arm = client.arm("arm")
            await simulator.wait_ready(client, self.process, self.process)
            async with client.session(record=False):
                return await fn(self)
