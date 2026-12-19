"""Drawing extension for the pinned RUA fixture, running in its own process."""

import json
import os
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

FIXTURE = (Path(__file__).resolve().parents[4] / "rua/examples/mujoco_sim")
sys.path.insert(0, str(FIXTURE))
import numpy as np
import scene
from mujoco_runtime import mujoco
from PIL import Image, ImageDraw

OUT = Path(os.environ["DRAW_OUTPUT"])
PICKUP = os.getenv("DRAW_PICKUP") == "1"
BASE_MODEL = scene.simulated_arm_model
PAPER = (0.23, 0, 0.012)
HALF = (0.095, 0.135)
RADIUS = 0.0016


def drawing_model(urdf):
    path, board = BASE_MODEL(urdf)
    xml = ET.parse(path)
    xml.find("compiler").set("meshdir", str(path.parent))
    # Counterbalance the arm while unpowered. The free marker retains gravity.
    for body in xml.iter("body"):
        body.set("gravcomp", "1")
    if PICKUP:
        dest = Path.cwd() / "empty-hand.xml"
        xml.write(dest)
        return dest, board
    hand = xml.find(".//body[@name='gripper_frame_link']")
    ET.SubElement(
        hand,
        "geom",
        name="barrel",
        type="capsule",
        fromto="0 0 -.015 0 0 .036",
        size=".0045",
        rgba="1 .48 .06 1",
        mass=".005",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        hand,
        "geom",
        name="nib",
        type="sphere",
        pos="0 0 .042",
        size=".0025",
        rgba=".02 .06 .2 1",
        mass=".001",
        solref=".026 1",  # compliant mounted marker to reduce contact chatter
        friction=".08 .001 .0001",
        priority="2",
    )
    dest = Path.cwd() / "mounted.xml"
    xml.write(dest)
    return dest, board


def prepare():
    xml = ET.parse(FIXTURE / "environment.xml")
    ET.SubElement(
        xml.find("worldbody"),
        "geom",
        name="paper",
        type="box",
        pos=".23 0 .006",
        size=".095 .135 .006",
        rgba=".96 .96 .96 1",
    )
    if PICKUP:
        # A free marker with a square rubber sleeve to prevent rolling.
        pen = ET.SubElement(
            xml.find("worldbody"), "body", name="marker", pos=".215 .174 .0152"
        )
        ET.SubElement(pen, "freejoint", name="marker_pose")
        ET.SubElement(
            pen,
            "geom",
            name="sleeve",
            type="box",
            size=".022 .015 .015",
            rgba="1 .43 .01 1",
            mass=".022",
            condim="6",
            friction="1.6 .009 .002",
            solref=".012 1",
            priority="1",
        )
        ET.SubElement(
            pen,
            "geom",
            name="shaft",
            type="capsule",
            fromto="-.034 0 0 .069 0 0",
            size=".006",
            rgba="1 .64 .04 1",
            mass=".009",
        )
        ET.SubElement(
            pen,
            "geom",
            name="nib",
            type="sphere",
            pos=".078 0 0",
            size=".0025",
            rgba=".01 .04 .16 1",
            mass=".001",
            friction=".08 .001 .0001",
            priority="2",
            solref=".01 1",
        )
    dest = Path.cwd() / "paper.xml"
    xml.write(dest)
    scene.simulated_arm_model = drawing_model
    return dest


class Ink:
    def __init__(self, model):
        self.nib = "nib" if PICKUP else "arm_nib"
        self.pair = {model.geom("paper").id, model.geom(self.nib).id}
        if PICKUP:
            self.pen = model.body("marker").id
            self.bodies = model.geom_bodyid
            self.jaws = {
                model.body("arm_gripper_link").id,
                model.body("arm_moving_jaw_so101_v1_link").id,
            }
        self.last = None
        self.segments = []
        self.log = (OUT / "trace.jsonl").open("w", buffering=1)
        self.previous = None
        self.saved_count = -1

    def sample(self, data):
        tip = data.geom(self.nib).xpos.copy()
        down = any(
            {c.geom1, c.geom2} == self.pair and c.dist <= 0 for c in data.contact
        )
        down = down and all(abs(tip[i] - PAPER[i]) <= HALF[i] for i in range(2))
        point = [round(float(x), 5) for x in tip]
        state = [point, bool(down), data.qpos.round(4).tolist()]
        if PICKUP:
            contacts = set()
            for c in data.contact:
                a, b = self.bodies[c.geom1], self.bodies[c.geom2]
                if self.pen in (a, b) and c.dist <= 0:
                    contacts.add(b if a == self.pen else a)
            state.append(
                {
                    "held": self.jaws.issubset(contacts),
                    "center": data.xpos[self.pen].round(5).tolist(),
                    "rotation": data.xquat[self.pen].round(5).tolist(),
                    "hand": data.body("arm_gripper_frame_link").xpos.round(5).tolist(),
                }
            )
        if state != self.previous:
            self.log.write(json.dumps([round(data.time, 4), *state]) + "\n")
            self.previous = state
        if not down:
            self.last = None
            return
        tip[2] = PAPER[2] + 0.0001
        if self.last is None or np.linalg.norm(tip - self.last) > 0.00065:
            start = self.last if self.last is not None else tip - [1e-6, 0, 0]
            self.segments.append((start, tip))
            self.last = tip

    def paint(self, view):
        for a, b in self.segments:
            if view.ngeom >= view.maxgeom:
                raise RuntimeError("Ink capacity reached")
            g = view.geoms[view.ngeom]
            kind = mujoco.mjtGeom.mjGEOM_CAPSULE
            mujoco.mjv_initGeom(
                g,
                kind,
                np.zeros(3),
                a,
                np.eye(3).ravel(),
                np.array([0.01, 0.035, 0.18, 1], dtype=np.float32),
            )
            mujoco.mjv_connector(g, kind, RADIUS, a, b)
            view.ngeom += 1

    def save(self):
        if self.saved_count == len(self.segments):
            return
        image = Image.new("RGB", (1080, 760), "white")
        draw = ImageDraw.Draw(image)

        def xy(p):
            return (540 - p[1] * 4000, 760 - (p[0] - 0.135) * 4000)

        for a, b in self.segments:
            draw.line([xy(a), xy(b)], fill="#102759", width=13)
            x, y = xy(b)
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#102759")
        image.save(OUT / "pending.png")
        (OUT / "pending.png").replace(OUT / "sheet.png")
        self.saved_count = len(self.segments)
