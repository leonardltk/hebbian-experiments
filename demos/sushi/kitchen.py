"""Offline and native RUA share one unactuated sushi fixture. Lengths in metres."""

import math
import sys
import tomllib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
RUA = (Path(__file__).resolve().parents[3] / "rua")
FX = RUA / "examples/mujoco_sim"
sys.path.insert(0, str(FX))
import scene
from arm_config import ArmConfig
from mujoco_runtime import mujoco as mj
from settings import MujocoSettings
from so101_model import ASSET_DIRECTORY, So101MujocoModelPin, simulated_arm_model

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
HAND = "arm_gripper_frame_link"
JAW = ("arm_gripper_link", "arm_moving_jaw_so101_v1_link")


def toml(path):
    return tomllib.loads(path.read_text())


def check_profile():
    profile = toml(FX / "profiles/single.toml")
    driver = toml(RUA / "robots/so101/profiles/so101-sim-only-no-real-arm.toml")
    pin = So101MujocoModelPin.load()
    if (
        profile["name"] != "so101-mujoco"
        or driver["driver"] != "simulator"
        or profile["extends"] != [driver["name"], "so101-soft-gripper-camera-assembly"]
        or not pin.model_path.is_file()
    ):
        raise RuntimeError("Require the cached single-arm SO-101 MuJoCo profile")
    return pin


def offline_config():
    pin = check_profile()
    common = toml(RUA / "robots/so101/profiles/so101-common.toml")
    urdf = ASSET_DIRECTORY / pin.urdf
    xml = ET.parse(urdf)
    limits = [xml.find(f".//joint[@name='{name}']/limit") for name in JOINTS]

    def bound(key):
        return [float(node.get(key)) for node in limits]

    return {
        "arm": ArmConfig(
            urdf=urdf,
            driven_joints=JOINTS,
            tool_link="gripper_frame_link",
            base_pose=None,
            lower_limits=bound("lower"),
            upper_limits=bound("upper"),
            joint_effort_limits=common["effort"]["joint_effort_limits"],
            reported_load_percent_per_radian_of_lead=common["effort"][
                "reported_load_percent_per_radian_of_lead"
            ],
            server={"joint_names": JOINTS},
            simulation_model={
                "effort_unit": common["effort"]["unit"],
                "initial_joint_positions_radians": None,
                "gripper_force_fraction": common["gripper"]["force_fraction"],
            },
        )
    }


@contextmanager
def fixture(world):
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)
        env = path / "scene.xml"
        world.write(env)

        def counterbalanced(urdf):
            src, camera = simulated_arm_model(urdf)
            tree = ET.parse(src)
            tree.find("compiler").set("meshdir", str(src.parent))
            for b in tree.iter("body"):
                b.set("gravcomp", "1")
            dest = path / "arm.xml"
            tree.write(dest)
            return dest, camera

        scene.simulated_arm_model = counterbalanced
        try:
            yield MujocoSettings(environment=env, timestep_seconds=0.002)
        finally:
            scene.simulated_arm_model = simulated_arm_model


def build(configs=None, **kw):
    check_profile()
    if configs is None:
        configs = offline_config()
    if list(configs) != ["arm"] or configs["arm"].server.joint_names != JOINTS:
        raise RuntimeError("Expected exactly one simulated SO-101")
    configs["arm"].simulation_model.initial_joint_positions_radians = [
        0,
        -0.6,
        0.6,
        1.5,
        -1.52,
    ]
    with fixture(environment(**kw)) as settings:
        model, data = scene.build_scene(configs, settings)
    if [model.actuator(i).name for i in range(model.nu)] != [
        "arm_" + j for j in JOINTS + ["gripper"]
    ] or not isinstance(model, mj.MjModel):
        raise RuntimeError("Unexpected MuJoCo model actuators")
    model.opt.impratio = 100
    model.opt.noslip_iterations = 4
    model.opt.iterations = 40
    return model, data


def fmt(x):
    if isinstance(x, (tuple, list, np.ndarray)):
        return " ".join(map(str, x))
    return str(x)


def add(parent, tag, **props):
    return ET.SubElement(parent, tag, **{k: fmt(v) for k, v in props.items()})


X, Z = 0.254, 0.032
SPINE, FLAP = 0.040, 0.060
HANDLE = X - SPINE - FLAP
Y = 0.0


def probe_scene():
    xml = ET.parse(FX / "environment.xml")
    world = xml.find("worldbody")
    add(
        world,
        "geom",
        type="box",
        pos=(HANDLE, 0, 0.011),
        size=(0.035, 0.008, 0.011),
        rgba=".78 .58 .37 1",
    )
    tab = add(world, "body", name="pull", pos=(HANDLE, Y, Z))
    add(tab, "freejoint", name="free_tab")
    add(
        tab,
        "geom",
        name="tab",
        type="cylinder",
        quat="1 1 0 0",
        size=(0.010, 0.014),
        mass=0.012,
        friction="1.7 .002 .0002",
        solref=".007 1",
        priority=1,
        rgba=".92 .14 .06 1",
    )
    return xml


class Planner:
    """Use a separate MuJoCo state for inverse kinematics. No plant state writes."""

    def __init__(self, m):
        self.m = m
        self.d = mj.MjData(m)

    def pose(self, x, z, *, y=Y, tilt=0.0, offset=0.009, depth=0.009):
        # Tool tips at the tab's lower edge. Allow for the one-sided jaw opening.
        q = np.array([-0.07, -0.6, 0.6, 1.57, -1.522])

        def errors():
            self.d.qpos[-6:-1] = q
            mj.mj_kinematics(self.m, self.d)
            h = self.d.body(HAND)
            r = h.xmat.reshape(3, 3)
            p = h.xpos - offset * r[:, 0] - depth * r[:, 2]
            return np.array(
                [
                    *(p - [x, y, z]),
                    0.1 * (q[1:4].sum() - math.pi / 2 + tilt),
                    0.1 * r[0, 0],
                ]
            )

        for _ in range(24):
            err = errors()
            if np.linalg.norm(err) < 1e-8:
                break
            jac = np.zeros((5, 5))
            for j in range(5):
                q[j] += 1e-6
                jac[:, j] = (errors() - err) / 1e-6
                q[j] -= 1e-6
            q -= np.clip(np.linalg.solve(jac, err), -0.3, 0.3)
        lo, hi = self.m.actuator_ctrlrange[:5].T
        if np.linalg.norm(errors()) > 1e-6 or min(q - lo) < 0 or min(hi - q) < 0:
            raise ValueError(
                f"out of reach {x:.3f} {z:.3f} tilt {tilt:.2f} q {q.round(4)}"
            )
        return q


def environment(probe=False, filling_dx=0.0, gap=0.004, edge=0.174):
    if probe:
        return probe_scene()
    xml = ET.parse(FX / "environment.xml")
    world = xml.find("worldbody")
    add(xml.getroot(), "compiler", angle="radian")
    xml.find("visual/global").set("offwidth", "1080")
    xml.find("visual/global").set("offheight", "720")
    xml.find("visual").append(ET.Element("quality", shadowsize="2048", offsamples="4"))
    # A fixed board with an overhanging pull. Only the mat's first edge is pinned.
    center = (edge + 0.334) / 2
    half = (0.334 - edge) / 2
    add(
        world,
        "geom",
        type="box",
        name="board",
        pos=(center, 0, 0.0145),
        size=(half, 0.087, 0.0145),
        rgba=".65 .39 .19 1",
    )
    add(
        world,
        "geom",
        type="box",
        name="base",
        pos=(X + 0.036 + gap / 2, 0, Z),
        size=(0.036 - gap / 2, 0.056, 0.003),
        rgba=".89 .69 .39 1",
    )
    # Two passive segments with one-way stops (no motors/springs).
    spine = add(world, "body", name="spine", pos=(X, 0, Z + 0.0001))
    add(
        spine,
        "joint",
        type="hinge",
        name="crease",
        axis=(0, 1, 0),
        range=(0, math.radians(94)),
        damping=0.0009,
        armature=0.00001,
        solreflimit=".006 1",
    )
    add(
        spine,
        "geom",
        type="box",
        name="side",
        pos=(-0.020, 0, 0),
        size=(0.0197, 0.056, 0.003),
        mass=0.013,
        rgba=".89 .69 .39 1",
        solref=".008 1",
    )
    flap = add(spine, "body", name="flap", pos=(-SPINE, 0, 0))
    add(
        flap,
        "joint",
        type="hinge",
        name="curl",
        axis=(0, 1, 0),
        range=(0, math.radians(106)),
        damping=0.0008,
        armature=0.00001,
        solreflimit=".006 1",
    )
    add(
        flap,
        "geom",
        type="box",
        name="lid",
        pos=(-0.019, 0, 0),
        size=(0.0187, 0.056, 0.003),
        mass=0.011,
        rgba=".89 .69 .39 1",
        solref=".008 1",
    )
    add(
        flap,
        "geom",
        type="box",
        name="strap",
        pos=(-0.049, 0, 0),
        size=(0.011, 0.004, 0.002),
        mass=0.002,
        rgba=".05 .36 .31 1",
    )
    pull = add(flap, "body", name="pull", pos=(-FLAP, 0, 0))
    add(pull, "joint", type="hinge", name="axle", axis=(0, 1, 0), damping=0.00004)
    add(
        pull,
        "geom",
        name="tab",
        type="cylinder",
        quat="1 1 0 0",
        size=(0.010, 0.014),
        mass=0.012,
        friction="1.7 .002 .0002",
        solref=".007 1",
        priority=1,
        rgba=".92 .14 .06 1",
    )
    rice = add(
        world, "body", name="filling", pos=(X + 0.020 + filling_dx, 0, Z + 0.0202)
    )
    add(rice, "freejoint", name="free_filling")
    add(
        rice,
        "geom",
        name="rice",
        type="cylinder",
        quat="1 1 0 0",
        size=(0.017, 0.061),
        mass=0.065,
        friction=".82 .002 .0005",
        condim=6,
        solref=".008 1",
        priority=1,
        rgba=".98 .94 .81 1",
    )
    from finish import decorate

    decorate(xml, world, spine, flap, rice, pull, add, center, half)
    return xml


GRIP_OFFSET = 0.0095


def route(m, offset=GRIP_OFFSET, depth=0.010):
    p = Planner(m)

    def at(x, z, t):
        return p.pose(x, z, offset=offset, depth=depth, tilt=t)

    yield "open", 1.7, at(HANDLE, Z + 0.044, 0.28), 0.52
    yield "descend", 1.0, at(HANDLE, Z, 0.28), 0.52
    yield "pinch", 1.25, at(HANDLE, Z, 0.28), 0.0
    for i, (a, b) in enumerate(
        [
            (10, 5),
            (25, 10),
            (40, 15),
            (55, 18),
            (70, 19),
            (82, 20),
            (90, 25),
            (90, 40),
            (90, 60),
            (90, 80),
            (90, 90),
        ]
    ):
        s, t = map(math.radians, (a, a + b))
        x = X - SPINE * math.cos(s) - FLAP * math.cos(t)
        z = Z + SPINE * math.sin(s) + FLAP * math.sin(t)
        q = at(x, z, 0.28 + 0.24 * (a + b) / 180)
        yield f"arc{i:02d}", 0.56, q, 0.0
    yield "release", 1.2, q, 0.52
    yield "clear", 1.0, at(x, z + 0.06, 0.56), 0.52
    yield "park", 1.3, at(0.222, 0.135, 0.49), 0.52


def nudge(m, target=0.26, z=0.065, tilt=0.5):
    p = Planner(m)

    def point(x, z):
        return p.pose(x, z, tilt=tilt, offset=0.0, depth=0.007)

    # RUA also returns to this pose during orderly shutdown. Keep the return
    # path clear of the raised pull on the folded mat.
    yield "stage", 0.5, p.pose(0.344, 0.14, tilt=0.62, offset=0.0, depth=0.007), 0
    yield "reach", 1.1, point(0.344, z), 0
    yield "roll", 1.6, point(target, z), 0
    yield "rise", 1.1, point(target + 0.009, 0.105), 0
    yield "return", 1.0, point(0.224, 0.122), 0
    yield "align", 1.0, next(route(m))[2], 0


def program(m, miss_mm=0.0):
    yield from nudge(m)
    yield from route(m, GRIP_OFFSET + miss_mm / 1000, 0.010)
