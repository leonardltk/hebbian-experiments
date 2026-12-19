"""Loopback-free offline fixture. Read only the cached, pinned model and simulator profile."""

import math
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = (Path(__file__).resolve().parents[3] / "rua")
PROFILE = ROOT / "examples/mujoco_sim/profiles/single.toml"
ASSETS = ROOT / "robots/so101"
PIN = "cebc667f5c8df182d08f248ce0760b8e4e2e71a0"
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def model_xml():
    profile = tomllib.loads(PROFILE.read_text())
    sim = tomllib.loads(
        (ASSETS / "profiles/so101-sim-only-no-real-arm.toml").read_text()
    )
    pin = tomllib.loads((ASSETS / "assets.toml").read_text())
    if (
        profile["name"] != "so101-mujoco"
        or sim["driver"] != "simulator"
        or sim["name"] not in profile["extends"]
        or pin["revision"] != PIN
    ):
        raise RuntimeError("Unexpected simulator identity")
    base = ROOT / ".cache/so101-mujoco-model" / PIN / pin["asset_directory"]
    tree = ET.parse(base / "robot-soft-gripper-camera.xml")
    if tree.getroot().get("model") != "so101_soft_gripper_camera":
        raise RuntimeError("Unrecognized MuJoCo plant")
    tree.find("compiler").set("meshdir", str(base))
    for node in tree.iter("body"):
        node.set("gravcomp", "1")
    return tree


def compile_model(tree):
    model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    if (
        not isinstance(model, mj.MjModel)
        or not model.names.startswith(b"so101_soft_gripper_camera\0")
        or model.nu != 6
        or tuple(model.actuator(i).name for i in range(6)) != JOINTS
        or tuple(model.joint(i).name for i in range(6)) != JOINTS
    ):
        raise RuntimeError("Expected isolated SO-101 MuJoCo fixture")
    return model


class IK:
    """Solve upright tool targets on a scratch state, separate from the dynamic model."""

    def __init__(self, model):
        self.model = model
        self.d = mj.MjData(model)
        self.d.qpos[:6] = [0, -0.6, 0.67, 1.50, 0, 0.35]
        self.j = np.empty((3, model.nv))

    def solve(self, target, jaw=0.35, reach=0, pitch=math.pi / 2):
        m, d = self.model, self.d
        q = d.qpos[:6]
        q[5] = jaw
        for _ in range(16):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            hand = d.body("gripper_frame_link")
            pos = hand.xpos + reach * hand.xmat[2::3]
            error = target - pos
            extra = np.array([pitch - sum(q[1:4]), q[0] + 0.04868 - q[4]])
            if np.max(np.abs(error)) < 1e-6 and np.max(np.abs(extra)) < 1e-5:
                return q.copy()
            mj.mj_jac(m, d, self.j, None, pos, hand.id)
            J = np.vstack((self.j[:, :5], [0, 1, 1, 1, 0], [-1, 0, 0, 0, 1]))
            q[:5] += np.clip(np.linalg.solve(J, np.r_[error, extra]), -0.25, 0.25)
        raise ValueError(f"Unreachable {target}, residual {error}")


def table(tree):
    opt = tree.find("option")
    opt.set("timestep", ".0025")
    opt.set("iterations", "40")
    opt.set("impratio", "100")
    opt.set("noslip_iterations", "3")
    w = tree.find("worldbody")
    visual = ET.SubElement(tree.getroot(), "visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="720")
    ET.SubElement(
        visual,
        "headlight",
        ambient=".42 .42 .42",
        diffuse=".54 .54 .54",
        specular=".1 .1 .1",
    )
    ET.SubElement(
        w,
        "light",
        pos=".35 -.3 .6",
        dir="-.2 .4 -1",
        directional="true",
        diffuse=".55 .55 .55",
    )
    ET.SubElement(
        w,
        "geom",
        name="floor",
        type="plane",
        size="0 0 .01",
        rgba=".11 .155 .18 1",
        friction=".8 .005 .0001",
    )
    return w


class Drive:
    """Time-scaled joint tracking. Only ctrl changes after the initial pose."""

    def __init__(self, model, start, reach=0):
        self.m = model
        self.ik = IK(model)
        self.d = mj.MjData(model)
        self.reach = reach
        self.last = np.array(start)
        self.q = self.target(self.last)
        self.d.qpos[:6] = self.d.ctrl[:] = self.q
        mj.mj_forward(self.m, self.d)
        self.trace = []
        self.steps = 0
        self.dt = self.m.opt.timestep
        self.gain = (
            -self.m.actuator_biasprm[:, 2] + self.m.dof_damping[:6]
        ) / self.m.actuator_gainprm[:, 0]

    def target(self, point):
        q = self.ik.solve(point[:3], point[3], self.reach)
        if np.any(q < self.m.actuator_ctrlrange[:, 0]) or np.any(
            q > self.m.actuator_ctrlrange[:, 1]
        ):
            raise ValueError(f"Outside actuator range {point} -> {q}")
        return q

    def move(self, point, duration, smooth=True):
        point = np.array(point)
        n = max(1, round(duration / self.dt))
        for k in range(1, n + 1):
            u = k / n
            frac = u * u * (3 - 2 * u) if smooth else u
            goal = self.last + (point - self.last) * frac
            q = self.target(goal)
            velocity = (q - self.q) / self.dt
            self.d.ctrl[:] = np.clip(
                q + self.gain * velocity,
                self.m.actuator_ctrlrange[:, 0],
                self.m.actuator_ctrlrange[:, 1],
            )
            self.q = q
            mj.mj_step(self.m, self.d)
            self.steps += 1
            self.sample()
        self.last = point

    def sample(self):
        pass
