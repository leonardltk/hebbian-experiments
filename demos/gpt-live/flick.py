"""One-step reinforcement learning for a fixed-start MuJoCo flick."""

import base64, io, json, math, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import tabletop

mj = tabletop.run.mujoco
import asyncio, tempfile
from collections import deque
from coach import validate, compact, Rejected, WINDOW
import recording
import loading
import flight as config
from rua_training import controller, Trial, build_job, trial_job, Job
from hebbian_rua.client.contract.server_api import JobRunCompleted

# Both pads hold the capsule with the wrist camera above the hand.
START = np.r_[np.radians(config.GRASP), 0.019]
SET_SHOT = dict(
    rest_tilt_deg=0,
    wrist_goal=float(START[3] + config.MODES["wrist"].travel[3]),
    release_fraction=config.MODES["wrist"].release,
    opening=config.MODES["wrist"].opening,
)


class Arena:
    def __init__(
        self,
        folder,
        tilt=SET_SHOT["rest_tilt_deg"],
        *,
        posture=None,
        physics_hz=1000,
        drop_only=False,
        angle_deg=0,
        radial=0,
        reach=0,
        stocked=False,
        grasp=None,
    ):
        self.tilt = tilt
        self.start = START.copy()
        self.start[2] -= math.radians(tilt)
        if posture is not None:
            if len(posture) != 5 or not np.isfinite(posture).all():
                raise ValueError("Expected a native five-axis simulation start")
            self.start[:5] = np.asarray(posture)
        if physics_hz not in (200, 1000):
            raise ValueError("Invalid integration frequency")
        self.cfg = tabletop.run.load_server_arms(folder)
        if drop_only and self.cfg["arm"].base_pose is None:
            # The transfer studio supplies its original fixture for playback.
            # Render the same mount as the separately validated sweep job.
            from hebbian_rua.client.contract.server_api import BasePose

            self.cfg["arm"].base_pose = BasePose(**config.SWEEP_MOUNT)
        m, d = tabletop.build_scene(
            self.cfg,
            tabletop.run.MujocoSettings(timestep_seconds=1 / physics_hz),
            drop_only=drop_only,
            with_cap=stocked or grasp is not None,
        )
        self.m, self.d = m, d
        if (angle_deg or radial or reach) and not drop_only:
            raise Rejected("Only pan practice can move Cup 2")
        self.angle_deg = angle_deg
        self.reach = reach
        self.target_xy = config.cup_at(angle_deg, radial)
        if angle_deg or radial:
            # Place the loose cup before the stationary grasp settles. No
            # object state is written while the controller is running.
            d.joint("far_cup_pose").qpos[:2] = self.target_xy
        self.pill = m.body("pill").geomadr[0]
        self.pads = {m.geom("arm_" + s + "_pad").id for s in ("fixed", "moving")}
        self.cup = m.body("far_cup").id
        self.stocked = stocked
        if stocked:
            d.ctrl[:] = d.qpos[-6:] = loading.HOME
            mj.mj_step(m, d, nstep=300)
            self.rest = d.qpos.copy()
            self.reset()
            return
        j = d.joint("pill_pose")
        if grasp is not None:
            self.start[-1] = loading.PINCH
            d.qpos[:] = grasp
            # Align the stationary controller encoder to its exact lower stop.
            # Transform the whole grasp together, without centering the pill.
            old = d.qpos[-6]
            angle = old - self.start[0]
            if abs(angle) > 0.002:
                raise Rejected("Pickup did not reach A")
            origin = [config.PAN_AXIS_X, 0]
            c, s = math.cos(angle), math.sin(angle)
            j.qpos[:2] = origin + np.array([[c, -s], [s, c]]) @ (j.qpos[:2] - origin)
            mj.mju_mulQuat(
                j.qpos[3:],
                np.array([math.cos(angle / 2), 0, 0, math.sin(angle / 2)]),
                j.qpos[3:].copy(),
            )
            d.qpos[-6] = self.start[0]
            d.ctrl[:] = self.start
            mj.mj_forward(m, d)
            self.rest = d.qpos.copy()
        else:
            d.ctrl[:] = d.qpos[-6:] = self.start
            d.qpos[-1] = 0.022
            mj.mj_forward(m, d)
            a, b = [d.geom("arm_" + s + "_pad") for s in ("fixed", "moving")]
            j = d.joint("pill_pose")
            j.qpos[:3] = (a.xpos + b.xpos) / 2
            rot = a.xmat.reshape(3, 3) @ d.geom(self.pill).xmat.reshape(3, 3).T
            mj.mju_mat2Quat(j.qpos[3:], rot.flatten())
            mj.mj_step(m, d, nstep=round(0.9 / m.opt.timestep))
            self.rest = d.qpos.copy()
        if drop_only:
            # MuJoCo soft constraints can settle nanoradians outside a stop.
            # Initialize the static scene at the actual legal encoder value.
            if abs(self.rest[-6] - config.PAN_LIMITS[0]) > 1e-6:
                raise Rejected("The sweep must start at the lower pan limit")
            self.rest[-6] = config.PAN_LIMITS[0]
        hand = d.body("arm_gripper_link")
        self.local_grasp = hand.xmat.reshape(3, 3).T @ (j.qpos[:3] - hand.xpos)
        self.reset()
        if (
            d.cam_xpos[m.camera("arm_wrist").id, 2]
            <= d.body("arm_gripper_link").xpos[2]
        ):
            raise Rejected("Camera must be above the wrist at rest")
        # Reject a reset that would eject the pill or start the arm moving.
        mj.mj_step(m, d, nstep=round(0.2 / m.opt.timestep))
        if (
            not self.pads <= self.contacts()
            or np.linalg.norm(j.qvel[:3]) > 0.001
            or max(abs(d.qvel[-6:])) > 0.001
        ):
            raise Rejected(
                f"Unstable initial grasp at {tilt:g}°. Choose a different rest tilt."
            )

    def check_sweep(self):
        """Verify the real two-pad tool centre at the middle of the pan arc."""
        m = self.m
        if m.nq not in (20, 27) or any(
            mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) >= 0 for n in ("cup",)
        ):
            raise Rejected("Unexpected sweep fixture")
        probe = mj.MjData(m)
        probe.qpos[:] = self.rest
        probe.qpos[-6:] = np.r_[0.0, self.start[1:5], 0.02041]
        mj.mj_forward(m, probe)
        mid = (probe.geom("arm_fixed_pad").xpos + probe.geom("arm_moving_pad").xpos) / 2
        cup = probe.joint("far_cup_pose").qpos[:3]
        gap = math.dist(mid[:2], cup[:2])
        if (
            abs(
                math.dist(mid[:2], (config.PAN_AXIS_X, 0))
                - config.ARC_RADIUS
                - self.reach / 1000
            )
            > 0.00025
            or abs(mid[2] - 0.221063) > 0.00025
            or math.dist(cup[:2], self.target_xy) > 0.0001
        ):
            raise Rejected("Gripper midpoint or cup outside the selected layout")
        return dict(
            target_pan_deg=self.angle_deg,
            reach_mm=self.reach,
            midpoint_xyz=mid.tolist(),
            cup_xyz=cup.tolist(),
            midpoint_distance_mm=round(gap * 1000, 5),
            midpoint_deg=config.PAN_MID,
        )

    def contacts(self):
        c = self.d.contact.geom
        return set(c[c[:, 0] == self.pill, 1]) | set(c[c[:, 1] == self.pill, 0])

    def reset(self):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:] = self.rest
        d.ctrl[:] = loading.HOME if self.stocked else self.start
        mj.mj_forward(m, d)
        if self.stocked:
            return
        if not self.pads <= self.contacts() or d.qvel.any():
            raise Rejected(
                f"Missing stationary two-pad contact at {self.tilt:g}°. Revise the tilt."
            )


def timing(arena, samples):
    # Ignore brief contact chatter. Measure loss of bilateral grip separately
    # from last arm contact, since a loose pill can ride one finger.
    wrist = np.abs([s[2][-3] for s in samples])
    peak = int(np.argmax(wrist))
    # Evaluate the rigid point that held the pill, even after the jaws separate.
    m = arena.m
    d = mj.MjData(m)
    d.qpos[:] = samples[peak][1]
    mj.mj_forward(m, d)
    hand = d.body("arm_gripper_link")
    point = hand.xpos + hand.xmat.reshape(3, 3) @ arena.local_grasp
    jac = np.zeros((3, m.nv))
    mj.mj_jac(m, d, jac, None, point, hand.id)
    velocity = jac @ samples[peak][2]
    held = np.array([arena.pads <= s[3] for s in samples])
    stable = round(0.020 / m.opt.timestep)
    loss = next(
        (i for i in range(len(samples) - stable + 1) if not held[i : i + stable].any()),
        len(samples) - 1,
    )
    # Ignore a residual opening command during the controller's enable phase.
    opening = next(
        (i for i, s in enumerate(samples) if s[0] > 0.12 and s[5][-1] > 0.026),
        len(samples),
    )
    return dict(
        grip_ms=round(samples[loss][0] * 1000) if loss < len(samples) - 1 else None,
        opening_ms=(
            round(samples[opening][0] * 1000) if opening < len(samples) else None
        ),
        start_radians=arena.rest[-6:].tolist(),
        rest_tilt_deg=arena.tilt,
        hand_velocity_peak=velocity.round(5).tolist(),
        rising_at_peak=bool(velocity[2] > 0 and velocity[1] > 0),
        peak_bend_deg=round(math.degrees(d.qpos[-3]), 2),
        grip_at_peak=bool(held[peak]),
        grip_minus_peak_ms=(
            round((samples[loss][0] - samples[peak][0]) * 1000)
            if loss < len(samples) - 1
            else None
        ),
        peak_ms=round(samples[peak][0] * 1000),
        wrist_peak_rad_s=round(float(wrist[peak]), 4),
        wrist_grip_rad_s=(
            round(float(wrist[loss]), 4) if loss < len(samples) - 1 else None
        ),
        bend_at_grip_loss_deg=(
            round(math.degrees(samples[loss][1][-3]), 2)
            if loss < len(samples) - 1
            else None
        ),
        slip=bool(loss + round(0.01 / m.opt.timestep) < opening),
        wrist_fraction=round(float(wrist[loss] / max(wrist[peak], 1e-6)), 3),
    )


def score(arena, samples, completed):
    # Use the last arm contact before free flight. Check for a re-grasp,
    # table bounce or support from another object before accepting a hit.
    m = arena.m
    base = m.body("arm_base_link").id
    pill = m.joint("pill_pose")
    pi = int(pill.qposadr[0])
    vi = int(pill.dofadr[0])
    ci = int(m.joint("far_cup_pose").qposadr[0])
    target = arena.rest[ci : ci + 3].copy()
    target[2] += config.RIM_HEIGHT
    touching = np.array([any(m.geom_bodyid[g] >= base for g in s[3]) for s in samples])
    clear = int(np.flatnonzero(touching)[-1]) + 1 if touching.any() else 0
    # Time thresholds stay the same at 200 Hz and 1000 Hz.
    stable = round(0.020 / m.opt.timestep)
    frame_stride = round((0.01 if m.opt.timestep <= 0.001 else 0.05) / m.opt.timestep)
    trace_stride = round(0.015 / m.opt.timestep)
    first_free = next(
        (
            i
            for i in range(1, len(samples) - stable + 1)
            if touching[i - 1] and not touching[i : i + stable].any()
        ),
        None,
    )
    recontact = first_free is not None and first_free < clear
    metrics = timing(arena, samples)
    if metrics["grip_ms"] is not None:
        loss = min(samples, key=lambda s: abs(s[0] * 1000 - metrics["grip_ms"]))
        metrics["grip_velocity"] = loss[2][vi : vi + 3].round(5).tolist()
    metrics["arm_recontact"] = recontact
    if first_free is not None:
        metrics["first_free_velocity"] = (
            samples[first_free][2][vi : vi + 3].round(5).tolist()
        )
        metrics["first_free_ms"] = round(samples[first_free][0] * 1000)
    released = 0 < clear < len(samples)
    flight = []
    evidence = dict(resting_xyz=samples[-1][1][pi : pi + 3].round(5).tolist())
    entered = False
    settled = 0
    error = None
    frames = []
    rise = vz = forward = 0.0
    last = samples[0][1][pi : pi + 3]
    airborne = released
    for i, (t, q, v, contacts, upright, ctrl) in enumerate(samples):
        pos = q[pi : pi + 3]
        cup = q[ci : ci + 3]
        if i == clear and released:
            origin = pos.copy()
            vel = v[vi : vi + 3]
            evidence.update(
                release_xyz=origin.round(5).tolist(),
                release_velocity=vel.round(5).tolist(),
                joint_velocity=v[-6:].round(4).tolist(),
            )
            vz = float(vel[2])
            toward = target[:2] - origin[:2]
            forward = float(vel[:2] @ toward / max(1e-8, np.linalg.norm(toward)))
        if i >= clear and airborne:
            rise = max(rise, float(pos[2] - origin[2]))
            if (i - clear) % trace_stride == 0:
                flight.append(pos.tolist())
            if i > clear and last[2] >= target[2] > pos[2] and error is None:
                cross = last + (pos - last) * (
                    (last[2] - target[2]) / (last[2] - pos[2])
                )
                evidence["crossing_xyz"] = cross.round(5).tolist()
                evidence["crossing_s"] = t
                error = math.dist(cross[:2], target[:2])
                evidence["gain_mm"] = round(
                    1000 * (math.dist(origin[:2], target[:2]) - error), 2
                )
                evidence["travel_mm"] = round(
                    1000 * math.dist(origin[:2], cross[:2]), 2
                )
                entered = error < config.RIM_CLEAR_RADIUS
            if contacts:
                airborne = False
        if entered:
            inside = (
                config.inside_cup2(math.dist(pos[:2], cup[:2]), pos[2] - cup[2])
                and upright > 0.98
                and np.linalg.norm(v[vi : vi + 3]) < 0.012
                and any(m.geom_bodyid[g] == arena.cup for g in contacts)
            )
            settled = settled + 1 if inside else 0
        if i % frame_stride == 0 or i == len(samples) - 1:
            frames.append((t, q, flight[-26:]))
        last = pos
    upward = bool(released and vz > 0 and rise > 0)
    hit = bool(
        completed
        and upward
        and forward > 0
        and not recontact
        and not metrics["slip"]
        and settled >= round(0.2 / m.opt.timestep)
    )
    if error is None:
        error = math.dist(last, target)
    # Prefer a real rising arc toward the target before optimizing range.
    reward = (
        -error
        + min(rise * 9, 0.25)
        + 0.45 * np.clip(vz, -0.5, 0.5)
        + 0.25 * np.clip(forward, -0.5, 0.5)
    )
    if not upward:
        reward -= 1.0
    if forward <= 0:
        reward -= 0.6
    if metrics["rising_at_peak"]:
        reward += 0.25
    if recontact:
        reward -= 1.5
    reward -= 0.85 * (1 - metrics["wrist_fraction"])
    if metrics["slip"]:
        reward -= 1.5
    if not completed or not released:
        reward = -5.0
    return (
        dict(
            **metrics,
            **evidence,
            flight_xyz=np.round(flight[:: max(1, len(flight) // 5)][:6], 4).tolist(),
            hit=hit,
            entered=bool(entered),
            settled_ms=round(settled * m.opt.timestep * 1000),
            mm=round(error * 1000, 2),
            reward=3.0 if hit else float(reward),
            upward=upward,
            rise=round(1000 * rise, 3),
            vz=round(vz, 4),
            forward=round(forward, 4),
            completed=completed,
            clear_s=samples[clear][0] if released else None,
        ),
        frames,
    )


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def progress(record):
    best = record["best"]
    return dict(
        progress=dict(
            n=record["n"],
            best=best["mm"],
            last=record["last"],
            hits=int(record["hit"]),
            bestN=best["n"],
            rise=best["rise"],
            vz=best["vz"],
            forward=best["forward"],
            hz=50,
            profile=best.get("profile", "rua"),
            finalOffset=best.get("final_offset_mm"),
            gripSpeed=round(100 * record["previous"]["wrist_fraction"]),
        )
    )


async def learn(folder_cfg, path, queue, parent):
    arena = Arena(folder_cfg)
    record = (
        json.loads(path.read_text())
        if path.exists()
        else dict(n=0, best=None, hit=False)
    )
    if record.get("profile", "rua") != "rua":
        raise ValueError("Expected an RUA checkpoint")
    recent = deque(maxlen=WINDOW)
    folder = path.parent / "frames"
    if record["n"]:
        log = path.with_suffix(".jsonl")
        known = {}
        if log.exists():
            with log.open() as logs:
                for line in logs:
                    try:
                        row = json.loads(line)
                        if record["n"] - WINDOW < row["n"] <= record["n"]:
                            known[row["n"]] = compact(row)
                    except (ValueError, KeyError, TypeError):
                        continue
        known[record["n"]] = compact(record["previous"])
        for n in range(max(1, record["n"] - WINDOW + 1), record["n"] + 1):
            recent.append(known.get(n, dict(n=n)))
        queue.put(progress(record))

    limits = (arena.m.actuator_ctrlrange[:5] + [0.06, -0.06]).round(5).tolist()
    ci = int(arena.m.joint("far_cup_pose").qposadr[0])
    pi = int(arena.m.joint("pill_pose").qposadr[0])
    scene = dict(
        reference_start=arena.rest[-6:].round(6).tolist(),
        cup_xyz=arena.rest[ci : ci + 3].round(5).tolist(),
        reference_pill_xyz=arena.rest[pi : pi + 3].round(5).tolist(),
        rim_height=config.RIM_HEIGHT,
        rim_radius=config.RIM_RADIUS,
        set_shot_reference=SET_SHOT,
        limits=limits,
    )

    async def perform(motion, saved_job=None):
        nonlocal arena
        validate(motion, limits)
        if os.getppid() != parent:
            raise RuntimeError("Studio closed")
        # A fresh, disabled simulator per setup prevents motion between resting poses.
        with (
            tempfile.TemporaryDirectory(dir=Path.cwd()) as root,
            controller(root) as (
                work,
                url,
                process,
            ),
        ):
            arena = Arena(work, motion["rest_tilt_deg"])
            job = build_job(arena.rest[-6:], motion, limits)
            if saved_job is not None and saved_job != job:
                raise RuntimeError("Replay pose or commands changed")
            queue.put(("pose", arena.rest.copy(), arena.tilt))
            trial = Trial(arena, work, url, process)
            samples, run = await trial.session(lambda t: t.run(job))
        if run.requested_steps != job.steps:
            raise RuntimeError("RUA job changed")
        result, frames = score(arena, samples, isinstance(run.phase, JobRunCompleted))
        fixed = [0, 1, 2, 4]
        result["held_drift_deg"] = (
            np.degrees(
                np.max(
                    np.abs(
                        np.array([q[-6:] for _, q, *_ in samples])[:, fixed]
                        - arena.rest[-6:][fixed]
                    ),
                    axis=0,
                )
            )
            .round(4)
            .tolist()
        )
        return result, frames, samples, job

    def review_request(rejections):
        return dict(
            **scene, n=record["n"], history=list(recent), rejections=rejections.copy()
        )

    while not record["hit"]:
        failures = []
        for revision in range(4):
            queue.put(dict(consult=review_request(failures)))
            decision = json.loads(await asyncio.to_thread(sys.stdin.readline))
            if decision["trials"] != [r["n"] for r in recent]:
                raise RuntimeError("Stale review")
            try:
                result, frames, samples, job = await perform(decision["motion"])
                break
            except Rejected as exc:
                reason = str(exc)[:1200]
                failures.append(dict(motion=decision["motion"], reason=reason))
                queue.put(dict(rejection=reason, revision=revision))
        else:
            queue.put(
                dict(
                    paused="Initial proposal and three revisions rejected. No throw counted."
                )
            )
            return
        record["n"] += 1
        record["last"] = result["mm"]
        record["hit"] = result["hit"]
        sample = dict(
            **result,
            n=record["n"],
            coach=decision,
            rejections=failures,
            job=job.model_dump(mode="json", exclude_none=True),
        )
        recent.append(compact(sample))
        record["previous"] = sample
        with path.with_suffix(".jsonl").open("a") as log:
            print(json.dumps(sample), file=log)
        if not record["best"] or result["reward"] > record["best"]["reward"]:
            record["best"] = sample
        save(path, record)
        queue.put(progress(record))
        selected = recording.sample(arena, samples, result)
        try:
            recording.write_signals(folder, record["n"], selected)
        except OSError:
            queue.put(
                dict(
                    adjustment="Sampled signals unavailable. Using remaining evidence."
                )
            )
        queue.put(
            (
                sample,
                result,
                frames,
                selected,
                None if record["hit"] else review_request([]),
            )
        )
    best = record["best"]
    job = Job.model_validate_json(json.dumps(best["job"]))
    result, frames, samples, job = await perform(best["coach"]["motion"], job)
    if result["hit"]:
        report = dict(
            simulation_only=True,
            operator_review_required=True,
            controller_hz=50,
            physics_hz=1000,
            profile="so101-mujoco",
            joint_names=arena.cfg["arm"].driven_joints,
            start_radians=arena.rest[-6:].tolist(),
            start_velocity=[0] * 6,
            required_grasp="stationary pill between both pads",
            training=best,
            replay=result,
            trace=[
                dict(seconds=t, measured_rad=q[-6:].tolist(), target_rad=ctrl.tolist())
                for t, q, v, c, u, ctrl in samples[19::20]
            ],
        )
        save(path.with_name("silver-lane-review.json"), report)
        save(path.with_name("silver-lane-job.json"), best["job"])
    queue.put((best, result, frames, None, None))


def measure_drop(arena, samples, result):
    """Use the pan encoder as the time origin, independent of enable/IPC delay."""
    start = next((i for i, s in enumerate(samples) if s[2][-6] > 0.01), None)
    result["hit"] = False
    result.pop("reward", None)  # This preset is not a wrist-learning episode.
    if start is None:
        result["drop"] = dict(valid=False, reason="Pan never started")
        return
    t0 = samples[start][0]
    jaw_at_rest = samples[start][5][-1]
    jaw = next((s for s in samples[start:] if s[5][-1] > jaw_at_rest + 1e-6), None)
    if not result["completed"] and not result.get("opening_ms"):
        # Small target adjustments on protective hold aren't a jaw command.
        jaw = None
    end = samples[-1]
    fixed = np.asarray([s[5][1:5] for s in samples[start:]])
    # Microradian rounding of RUA joint targets is permitted.
    fixed_moved = (
        np.ptp(fixed, axis=0).max() > 1e-5 or max(result["held_drift_deg"]) > 0.1
    )
    drop = dict(
        start_s=t0,
        end_deg=round(math.degrees(end[1][-6]), 3),
        command_ms=round((jaw[0] - t0) * 1000) if jaw else None,
        command_deg=round(math.degrees(jaw[1][-6]), 3) if jaw else None,
        release_ms=None,
        release_deg=None,
        release_speed=None,
    )
    if result["clear_s"] is not None:
        free = min(samples, key=lambda s: abs(s[0] - result["clear_s"]))
        drop.update(
            release_ms=round((free[0] - t0) * 1000),
            release_deg=round(math.degrees(free[1][-6]), 3),
            release_speed=round(abs(float(free[2][-6])), 4),
        )
    drop["at_b"] = bool(
        result["completed"]
        and abs(drop["end_deg"] - config.PAN_B) <= 0.25
        and abs(end[2][-6]) <= 0.01
    )
    reason = None
    if not result["completed"]:
        # The protective hold can change the idle targets. Report the
        # controller stop before considering post-stop target variation.
        reason = result.get("stop_reason") or "RUA stopped the sweep"
    elif fixed_moved:
        reason = "A non-pan joint moved during the drop"
    elif not drop["at_b"]:
        reason = "Pan did not settle at B"
    elif jaw is None or result["clear_s"] is None:
        reason = "No commanded release"
    elif result["slip"] or result["clear_s"] <= jaw[0]:
        reason = "Grip lost before opening"
    elif result["arm_recontact"]:
        reason = "Arm touched the pill again"
    elif (
        free[2][-6] <= 0.01
        or result["release_velocity"][0] <= 0
        or result["release_velocity"][2] > 0
        or result["upward"]
    ):
        reason = "No downward drop during the sweep"
    elif not result.get("crossing_xyz"):
        reason = "No unobstructed rim crossing"
    result["drop"] = dict(
        **drop, valid=reason is None, reason=reason, **arena.check_sweep()
    )
    # A drop is successful without an upward launch. Keep wrist scoring separate.
    result["hit"] = bool(
        reason is None and result["entered"] and result["settled_ms"] >= 200
    )


async def run_trial(choice, queue, parent):
    mode, hz = choice["mode"], choice["hz"]
    spec = config.MODES[mode]
    if os.getppid() != parent:
        raise RuntimeError("Studio closed")
    with (
        tempfile.TemporaryDirectory(dir=Path.cwd()) as root,
        controller(root, hz, sweep=mode == "drop") as (work, url, process),
    ):
        arena = Arena(
            work,
            posture=config.drop_pose(choice["reach"])
            if "reach" in choice
            else np.radians(spec.rest),
            physics_hz=1000,
            drop_only=mode == "drop",
            angle_deg=choice.get("angle_deg", 0),
            radial=choice.get("radial", 0),
            reach=choice.get("reach", 0),
            grasp=choice.get("grasp"),
        )
        if not np.allclose(
            arena.d.joint("far_cup_pose").qpos[:2], arena.target_xy, atol=0.0001
        ):
            raise Rejected("Unexpected Cup 2 position")
        if mode == "drop":
            arena.check_sweep()
        job = trial_job(
            arena.rest[-6:],
            mode,
            arena.m.actuator_ctrlrange[:5],
            choice.get("trigger_pct"),
            tracked=choice.get("tracked", False),
            reach=choice.get("reach", 0),
        )
        queue.put(("pose", arena.rest.copy(), None))
        t = Trial(arena, work, url, process)
        samples, run = await t.session(lambda trial: trial.run(job))
    if run.requested_steps != job.steps:
        raise RuntimeError("RUA job changed")
    result, frames = score(arena, samples, isinstance(run.phase, JobRunCompleted))
    fixed = [i for i in range(5) if i not in spec.axes]
    drift = np.abs(np.array([q[-6:-1] for _, q, *_ in samples]) - arena.rest[-6:-1])
    result["held_drift_deg"] = np.degrees(drift[:, fixed].max(axis=0)).round(4).tolist()
    result["peak_rad_s"] = (
        np.abs([v[-6:-1] for _, _, v, *_ in samples]).max(axis=0).round(5).tolist()
    )
    if (
        max(result["peak_rad_s"]) > config.MAX_SPEED
        or max(result["held_drift_deg"]) > 1.0
    ):
        raise Rejected("Measured speed or held-axis drift outside the trial envelope")
    if mode == "drop":
        if not result["completed"]:
            failure = getattr(run.phase, "failure", None)
            if "missed pass-through waypoint" in str(getattr(failure, "detail", "")):
                result["stop_reason"] = "RUA stopped before confirming the jaw waypoint"
        measure_drop(arena, samples, result)
    result.update(mode=mode, hz=hz, physics_hz=1000)
    if "angle_deg" in choice:
        # The reviewer gets only camera images and encoder/control readings.
        # Match these to actual frame times, without sampling by pill events.
        result["encoders"] = {
            round(1000 * t): [
                round(1000 * t),
                round(math.degrees(q[-6]), 3),
                round(float(v[-6]), 4),
                round(math.degrees(q[-1]), 3),
                round(math.degrees(ctrl[-1]), 3),
            ]
            for t, q, v, _, _, ctrl in samples
        }
    # Trial results never enter the wrist checkpoint or the review export path.
    queue.put((dict(n=1, hit=result["hit"]), result, frames, None, None))


def sweep_camera(cfg):
    cam = tabletop.overview(cfg)
    cam.lookat[:] = [0.044, 0.018, 0.16]
    cam.distance, cam.azimuth, cam.elevation = 0.66, 60, -68
    return cam


def observer_camera(model):
    # Approximate the external webcam on the right-hand table clamp.
    # One fixed, unmirrored lens for playback and visual feedback.
    model.vis.global_.fovy = 61
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.04, 0.069, 0.135]
    cam.distance, cam.azimuth, cam.elevation = 0.55, 195, -45
    return cam


def main():
    from queue import Queue
    from threading import Thread

    folder = Path(sys.argv[1])
    path = Path(sys.argv[2])
    parent = os.getppid()
    choice = None
    if len(sys.argv) != 3:
        if len(sys.argv) not in (6, 7, 8, 10) or sys.argv[3] != "--trial":
            raise ValueError("Use --trial with a listed motion and frequency")
        choice = config.select(
            sys.argv[4],
            int(sys.argv[5]),
            float(sys.argv[6]) if len(sys.argv) >= 7 else None,
        )
    dropping = choice is not None and choice["mode"] == "drop"
    observing = len(sys.argv) in (8, 10)
    if observing:
        if not dropping:
            raise ValueError("Expected pan camera mode")
        offset = int(sys.argv[7])
        radial, reach = map(int, sys.argv[8:]) if len(sys.argv) == 10 else (0, 0)
        config.cup_at(offset, radial)
        choice.update(
            angle_deg=offset,
            radial=radial,
            reach=reach,
            tracked=bool(
                radial and choice["trigger_pct"] != config.DROP_TRIGGERS[choice["hz"]]
            ),
        )
    playback = (
        Arena(
            folder,
            posture=config.drop_pose(choice["reach"])
            if observing
            else np.radians(config.MODES[choice["mode"]].rest),
            drop_only=dropping,
            angle_deg=choice.get("angle_deg", 0),
            radial=choice.get("radial", 0),
            reach=choice.get("reach", 0),
            stocked=observing,
            physics_hz=1000,
        )
        if choice
        else Arena(folder)
    )
    if dropping:
        playback.check_sweep()
    m, d = playback.m, mj.MjData(playback.m)
    cam = sweep_camera(playback.cfg) if dropping else tabletop.overview(playback.cfg)
    if observing:
        cam = observer_camera(m)
    if not dropping:
        cam.lookat[:] = [0.084, 0.096, 0.20]
        cam.distance, cam.azimuth, cam.elevation = 0.825, 216, -26
    queue = Queue(maxsize=3)
    completed = []

    def send(**fields):
        print(json.dumps(fields), flush=True)

    def train():
        try:
            if choice:
                try:
                    asyncio.run(run_trial(choice, queue, parent))
                except Rejected as exc:
                    queue.put(dict(paused="RUA trial unavailable · " + str(exc)[:280]))
            else:
                asyncio.run(learn(folder, path, queue, parent))
            completed.append(True)
        finally:
            queue.put(None)

    with mj.Renderer(m, 480, 640) as renderer:

        def camera_jpeg(quality):
            rgb = renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
            return base64.b64encode(buf.getvalue()).decode()

        def show_rest(q, tilt):
            d.qpos[:] = q
            d.mocap_pos[:] = [0, 0, -1]
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            send(
                frame=camera_jpeg(90),
                viewer_pose=q.tolist() if observing else None,
                attempt=None,
                stage=(
                    f"A · {config.PAN_A:.2f}° · Pill held between jaws"
                    if dropping
                    else (
                        "Starting from rest · Pill held"
                        if choice
                        else f"Rest tilt {tilt:g}° · Pill held"
                    )
                ),
                degrees=np.degrees(q[-6:]).round(1).tolist(),
            )

        ready = (playback.rest.copy(), playback.tilt)
        snapshot = Path("viewer.json")
        previous = (
            json.loads(snapshot.read_text())
            if observing and snapshot.is_file()
            else None
        )
        reset_only = previous and previous["reset_only"]
        setup = []
        if observing:
            second = bool(previous and previous.get("second"))
            try:
                setup = loading.prepare(
                    playback,
                    mj,
                    previous["pose"] if previous else None,
                    reset_only,
                    second,
                )
            except ValueError as error:
                send(paused=str(error))
                return
            if not reset_only:
                choice["grasp"] = playback.d.qpos.copy()
        if not reset_only:
            Thread(target=train, daemon=True).start()
        start = time.monotonic()
        for idx, (label, q, speed, jaw_target) in enumerate(setup):
            d.qpos[:] = q
            d.mocap_pos[:] = [0, 0, -1]
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            jpeg = camera_jpeg(90)
            time.sleep(max(0, start + idx * 0.03 - time.monotonic()))
            send(
                frame=jpeg,
                viewer_pose=q.tolist(),
                attempt=None,
                returning=True,
                stage=label,
                loading_sensor=[
                    (idx - len(setup)) * 30,
                    round(math.degrees(q[-6]), 3),
                    round(speed, 4),
                    round(math.degrees(q[-1]), 3),
                    round(math.degrees(jaw_target), 3),
                ],
                degrees=np.degrees(q[-6:]).round(1).tolist(),
            )
        if reset_only:
            return
        if not observing:
            show_rest(*ready)
        while (packet := queue.get()) is not None:
            if isinstance(packet, dict):
                if "consult" in packet:
                    show_rest(*ready)
                send(**packet)
                continue
            if isinstance(packet[0], str) and packet[0] == "pose":
                ready = packet[1:]
                show_rest(*ready)
                continue
            sample, result, frames, selected, review = packet
            if selected:
                try:
                    recording.sheet(
                        path.parent / "frames",
                        sample["n"],
                        selected,
                        playback,
                        renderer,
                        cam,
                        mj,
                    )
                except Exception:
                    send(adjustment="Video unavailable. Using recorded signals.")

            # Start the next review only after the synchronized sheet is on disk.
            if review is not None:
                send(review_during_replay=review)
            rate = 3 if review is not None else 1
            start = time.monotonic()
            release = result["clear_s"] or 0.0
            drop = result.get("drop", {})
            encoders = result.pop("encoders", {})
            for idx, (t, q, trace) in enumerate(frames):
                if rate > 1 and idx % 10 and idx != len(frames) - 1:
                    continue
                if choice and idx % 3 and idx != len(frames) - 1:
                    continue
                d.qpos[:] = q
                d.mocap_pos[:] = [0, 0, -1]
                for i, pt in enumerate([] if observing else trace[-26:]):
                    d.mocap_pos[i] = pt
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera=cam)
                image = camera_jpeg(90 if observing else 84)
                if observing and idx == 0:
                    import rim

                    estimate = rim.measure(
                        np.asarray(Image.open(io.BytesIO(base64.b64decode(image))))
                    )
                    send(camera_fit=estimate)
                time.sleep(max(0, start + t / rate - time.monotonic()))
                if dropping:
                    ms = round(1000 * (t - drop.get("start_s", t)))
                    if ms <= 0:
                        stage = "A · Pill held"
                    elif (
                        drop.get("release_ms") is not None and ms >= drop["release_ms"]
                    ):
                        stage = (
                            "Pill free"
                            if t < result.get("crossing_s", release + 0.2)
                            else "Continuing to B"
                        )
                        if abs(math.degrees(q[-6]) - config.PAN_B) < 0.25:
                            stage = "B · Sweep complete"
                    elif (
                        drop.get("command_ms") is not None and ms >= drop["command_ms"]
                    ):
                        stage = "Opening jaws"
                    else:
                        stage = "Pan only · Pill held"
                    stage += f" · {max(0, ms) / 1000:.2f} s"
                elif result["grip_ms"] is None or t * 1000 < result["grip_ms"]:
                    stage = "Gripping"
                else:
                    stage = "Jaw opening" if not release or t < release else "Released"
                send(
                    frame=image,
                    viewer_pose=q.tolist() if observing else None,
                    sensor=encoders.get(round(t * 1000)),
                    attempt=sample["n"],
                    stage=f"{rate}× · " + stage,
                    degrees=np.degrees(q[-6:]).round(1).tolist(),
                )
            if result["hit"] and not observing:
                overhead = mj.MjvCamera()
                overhead.azimuth, overhead.elevation = 180, -89.95
                overhead.distance = 0.174
                overhead.lookat[:] = d.joint("far_cup_pose").qpos[:3] + [
                    0,
                    0,
                    config.RIM_HEIGHT / 2,
                ]
                d.mocap_pos[:] = [0, 0, -1]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera=overhead)
                buf = io.BytesIO()
                Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=92)
                send(overhead=base64.b64encode(buf.getvalue()).decode())
            send(replay=dict(n=sample["n"], verification=selected is None, **result))
            if sample["hit"] and not choice:
                time.sleep(2)
    if not completed:
        raise RuntimeError("Training interrupted")


if __name__ == "__main__":
    main()
