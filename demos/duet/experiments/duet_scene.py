"""One bimanual RUA plant. Only a measured nib/paper contact can create a mark."""

import json
from xml.etree import ElementTree as ET

import drawing_scene as ds
import numpy as np
from mujoco_runtime import mujoco
from optics import CENTER, FOV, PALETTE, SIDES, basis, page
from PIL import Image, ImageDraw
from settings import MujocoSettings
from so101_model import So101MujocoModelPin


def home(side):
    return [-0.18 if side == "left" else 0.18, -0.6, 0.6, 1.0, 0.0]


RGB = {"left": [0.008, 0.065, 0.76, 1], "right": [0.92, 0.017, 0.034, 1]}


def make_scene(configs):
    if set(configs) != set(SIDES) or ds.PICKUP:
        raise ValueError("Only the mounted bimanual simulator is supported")
    if not So101MujocoModelPin.load().model_path.is_file():
        raise ValueError("Need the pre-cached SO-101 mesh")
    path = ds.prepare()
    xml = ET.parse(path)
    for side in SIDES:
        configs[side].simulation_model.initial_joint_positions_radians = home(side)
        b = basis(side)
        ET.SubElement(
            xml.find("worldbody"),
            "camera",
            name=side + "_page",
            pos=" ".join(map(str, CENTER + 0.325 * b[2])),
            xyaxes=" ".join(map(str, b[:2].ravel())),
            fovy=str(FOV),
        )
    xml.write(path)
    settings = MujocoSettings(environment=path)
    model, data = ds.scene.build_scene(configs, settings)
    for side in SIDES:
        model.geom(side + "_barrel").rgba[:] = RGB[side]
        # A compliant felt tip damps the observed chatter of the hard single-arm nib.
        nib = model.geom(side + "_nib")
        nib.solref[:] = [0.032, 1.0]
        nib.solimp[:] = [0.55, 0.75, 0.001, 0.5, 2.0]
    return model, data, settings


class DuetInk:
    def __init__(self, model, output):
        self.nibs = {s: model.geom(s + "_nib").id for s in SIDES}
        self.paper = model.geom("paper").id
        self.sides = {
            g.id: s
            for s in SIDES
            for g in (model.geom(i) for i in range(model.ngeom))
            if model.body(int(g.bodyid[0])).name.startswith(s + "_")
        }
        self.prev = {s: None for s in SIDES}
        self.segments = []
        self.log = (output / "trace.jsonl").open("x", buffering=1) if output else None
        self.output = output
        self.last = None
        self.saved = -1

    def sample(self, data):
        contacting = set()
        cross = False
        for c in data.contact:
            if c.dist > 0:
                continue
            a, b = int(c.geom1), int(c.geom2)
            if self.paper in (a, b):
                contacting.add(b if a == self.paper else a)
            if a in self.sides and b in self.sides and self.sides[a] != self.sides[b]:
                cross = True
        row = {"q": data.qpos.round(6).tolist(), "cross": cross}
        for side, nib in self.nibs.items():
            p = data.geom(nib).xpos
            down = nib in contacting and bool(
                np.all(np.abs(p[:2] - CENTER[:2]) <= ds.HALF)
            )
            row[side] = {"tip": p.round(7).tolist(), "down": down}
        if row != self.last:
            self.log.write(json.dumps(dict(t=round(data.time, 5), **row)) + "\n")
            self.last = row
        self.accumulate(row)

    def accumulate(self, row):
        for s in SIDES:
            if not row[s]["down"]:
                self.prev[s] = None
                continue
            p = np.array(row[s]["tip"])
            p[2] = CENTER[2] + 0.0001
            prev = self.prev[s]
            if prev is None or np.linalg.norm(p - prev) > 0.00055:
                self.segments.append(
                    (s, prev if prev is not None else p - [1e-6, 0, 0], p)
                )
                self.prev[s] = p

    def paint(self, scene):
        kind = mujoco.mjtGeom.mjGEOM_CAPSULE
        for side, a, b in self.segments:
            if scene.ngeom >= scene.maxgeom:
                raise RuntimeError("Ink capacity reached")
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                g,
                kind,
                np.zeros(3),
                a,
                np.eye(3).ravel(),
                np.array(RGB[side], np.float32),
            )
            mujoco.mjv_connector(g, kind, ds.RADIUS, a, b)
            scene.ngeom += 1

    def save(self):
        if self.saved == len(self.segments):
            return
        img = Image.new("RGB", (1080, 760), "#fffefa")
        d = ImageDraw.Draw(img)

        def xy(p):
            u, v = page(p)
            return (540 + 4 * u, 380 - 4 * v)

        for side, a, b in self.segments:
            x, y = xy(b)
            d.line([xy(a), xy(b)], fill=PALETTE[side], width=13)
            d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=PALETTE[side])
        img.save(self.output / "sheet.png")
        self.saved = len(self.segments)
