"""Attach a simulated paddle and free salad slices to the pinned RUA fixture."""

import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

from recipe import FOOD_R, HOME, LANES, PLATE, PLATE_R, origin

RUA = (Path(__file__).resolve().parents[3] / "rua")
FIXTURE = RUA / "examples/mujoco_sim"
sys.path.insert(0, str(FIXTURE))
import scene
from settings import MujocoSettings
from so101_model import So101MujocoModelPin, simulated_arm_model


def fmt(values):
    return " ".join(f"{v:.8f}" for v in values)


def visual(body, shape, pos, size, rgb, **attrs):
    return ET.SubElement(
        body,
        "geom",
        type=shape,
        pos=fmt(pos),
        size=fmt(size),
        rgba=rgb + " 1",
        contype="0",
        conaffinity="0",
        mass="0",
        **attrs,
    )


def mount(urdf, folder):
    # Refuse cache preparation (which could fetch remote assets).
    if not So101MujocoModelPin.load().model_path.is_file():
        raise FileNotFoundError("Prepare the pinned SO-101 model first.")
    path, board = simulated_arm_model(urdf)
    tree = ET.parse(path)
    tree.find("compiler").set("meshdir", str(path.parent))
    for body in tree.iter("body"):
        body.set("gravcomp", "1")
    hand = tree.find(".//body[@name='gripper_frame_link']")
    ET.SubElement(
        hand,
        "geom",
        name="handle",
        type="capsule",
        fromto="0 0 -.006 0 0 .025",
        size=".0035",
        rgba=".95 .66 .2 1",
        mass=".004",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        hand,
        "geom",
        name="paddle",
        type="box",
        pos="0 0 .033",
        size=".019 .003 .009",
        rgba=".01 .68 .59 1",
        mass=".007",
        solref=".01 1",
        priority="2",
        friction=".10 .001 .0001",
    )
    target = folder / "utensil.xml"
    tree.write(target)
    return target, board


def slice_prop(world, item):
    x, y = origin(item)
    food = ET.SubElement(world, "body", name=item, pos=fmt([x, y, 0.0081]))
    ET.SubElement(food, "freejoint", name=item + "_pose")
    skin, flesh, seed = {
        "tomato": (".79 .045 .03", "1 .20 .10", "1 .78 .43"),
        "cucumber": (".025 .38 .12", ".58 .84 .30", ".95 1 .66"),
        "carrot": (".96 .28 .01", "1 .53 .045", "1 .77 .20"),
    }[item]
    ET.SubElement(
        food,
        "geom",
        name=item + "_slice",
        type="cylinder",
        size=fmt([FOOD_R, 0.008]),
        rgba=skin + " 1",
        mass=".022",
        friction=".45 .001 .0001",
        solref=".012 1",
        priority="1",
    )
    visual(food, "cylinder", (0, 0, 0.0081), (0.0135, 0.0002), flesh)
    if item == "carrot":
        visual(food, "cylinder", (0, 0, 0.00845), (0.008, 0.0002), skin)
        visual(food, "cylinder", (0, 0, 0.0088), (0.0055, 0.0002), seed)
    else:
        for i in range(3):
            theta = i * 2 * math.pi / 3

            def point(r, t):
                return (r * math.cos(t), r * math.sin(t), 0.0084)

            if item == "tomato":
                visual(food, "cylinder", point(0.007, theta), (0.005, 0.0002), skin)
            for d in [-0.29, 0, 0.29]:
                x1, y1, _ = point(0.008, theta + d)
                visual(
                    food,
                    "ellipsoid",
                    (x1, y1, 0.0088),
                    (0.002, 0.0009, 0.0003),
                    seed,
                    quat=fmt(
                        [math.cos((theta + d) / 2), 0, 0, math.sin((theta + d) / 2)]
                    ),
                )
    # An empty coloured rest mark remains visible after the slice moves.
    visual(world, "cylinder", (x, y, 0.00002), (0.020, 0.00002), skin)
    visual(world, "cylinder", (x, y, 0.00006), (0.018, 0.00002), ".15 .23 .24")


def environment(folder):
    tree = ET.parse(FIXTURE / "environment.xml")
    texture = tree.find(".//texture[@name='floor']")
    texture.attrib.update(rgb1=".095 .16 .18", rgb2=".10 .17 .19", mark="none")
    tree.find(".//material[@name='floor']").attrib.update(
        reflectance="0", specular=".05"
    )
    tree.find("visual/global").attrib.update(offwidth="1280", offheight="960")
    tree.find("visual/headlight").attrib.update(
        diffuse=".35 .35 .35", ambient=".35 .35 .35"
    )
    world = tree.find("worldbody")
    world.find("light").attrib.update(diffuse=".44 .44 .44", specular=".15 .15 .15")
    # A very low 0.35 mm plate for the sliding task. Physical top and visual glaze.
    ET.SubElement(
        world,
        "geom",
        name="plate",
        type="cylinder",
        pos=fmt([*PLATE, -0.00165]),
        size=fmt([PLATE_R, 0.002]),
        rgba=".08 .44 .41 1",
        friction=".6 .001 .0001",
    )
    for i, (radius, color) in enumerate(
        [(0.081, ".79 .75 .63"), (0.075, ".28 .60 .54"), (0.0735, ".85 .82 .74")]
    ):
        visual(
            world,
            "cylinder",
            (*PLATE, 0.00039 + i * 0.00006),
            (radius, 0.000025),
            color,
        )
    for item in LANES:
        slice_prop(world, item)
    target = folder / "salad.xml"
    tree.write(target)
    return target


def build(configs, folder):
    if list(configs) != ["arm"] or configs["arm"].sim_plant is None:
        raise ValueError("Requires a single simulated plant.")
    configs["arm"].simulation_model.initial_joint_positions_radians = HOME.copy()
    settings = MujocoSettings(environment=environment(folder))
    original = scene.simulated_arm_model
    try:
        scene.simulated_arm_model = lambda path: mount(path, folder)
        model, data = scene.build_scene(configs, settings)
    finally:
        scene.simulated_arm_model = original
    model.opt.impratio = 100
    model.opt.noslip_iterations = 4
    return model, data, settings


def view(configs):
    camera = scene.overview_camera(configs)
    camera.lookat[:] = [0.134, 0.098, 0.067]
    camera.distance = 0.610
    camera.azimuth = 105
    camera.elevation = -68
    return camera


class Measurements:
    def __init__(self, model, folder):
        self.paddle = model.geom("arm_paddle").id
        self.floor = model.geom("floor").id
        self.plate = model.geom("plate").id
        self.food = {model.geom(i + "_slice").id: i for i in LANES}
        self.log = (folder / "trace.jsonl").open("x", buffering=1)

    def sample(self, data):
        hits, support, bad_contact = set(), set(), set()
        for c in data.contact:
            if c.dist > 0:
                continue
            for a, b in [(c.geom1, c.geom2), (c.geom2, c.geom1)]:
                if a in self.food:
                    if b == self.paddle:
                        hits.add(self.food[a])
                    elif b == self.plate:
                        support.add(self.food[a])
                    elif b != self.floor:
                        bad_contact.add(self.food[a])
                elif a == self.paddle and b in (self.plate, self.floor):
                    bad_contact.add("paddle on surface")
        row = {
            "t": round(data.time, 5),
            "q": data.qpos.round(7).tolist(),
            "xyz": {
                k: data.joint(k + "_pose").qpos[:3].round(7).tolist() for k in LANES
            },
            "paddle": data.geom("arm_paddle").xpos.round(6).tolist(),
            "hits": sorted(hits),
            "supported": sorted(support),
            "unexpected": sorted(bad_contact),
        }
        self.log.write(json.dumps(row, separators=(",", ":")) + "\n")
