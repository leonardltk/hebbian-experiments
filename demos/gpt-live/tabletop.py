"""Open containers and a loose capsule for the native SO-101 fixture."""

import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

FIXTURE = Path(__file__).resolve().parents[3] / "rua/examples/mujoco_sim"
sys.path.insert(0, str(FIXTURE))
import run

PURPLE = ".57 .16 .49 1"
CREAM = "1 .91 .72 1"
RED = ".43 .055 .095 1"


def vec(*values):
    return " ".join(f"{v:.8g}" for v in values)


def body(world, name, x, y, z):
    obj = ET.SubElement(world, "body", name=name, pos=vec(x, y, z))
    ET.SubElement(obj, "freejoint", name=name + "_pose")
    return obj


def geom(obj, kind, pos, size, color, mass, **kw):
    attrs = dict(type=kind, pos=vec(*pos), size=vec(*size), rgba=color, mass=str(mass))
    if not mass:
        attrs.update(contype="0", conaffinity="0")
    else:
        attrs.update(friction=".85 .002 .0001", condim="4", solref=".012 1")
    attrs.update(kw)
    return ET.SubElement(obj, "geom", **attrs)


def vessel(obj, bottom, top, height, color, mass, cup=False):
    # Sloped panels form a hollow ring. Decorative trim adds no collision hull.
    n = 40
    tilt = math.atan2(top - bottom, height)
    geom(
        obj,
        "cylinder",
        (0, 0, 0.0015),
        (bottom, 0.0015),
        CREAM if cup else color,
        mass * 0.35,
    )
    for i in range(n):
        a = 2 * math.pi * i / n
        x, y = math.cos(a), math.sin(a)

        def panel(r, z, depth, h, tint, weight=0, slope=tilt):
            rot = vec(
                math.cos(a / 2) * math.cos(slope / 2),
                -math.sin(a / 2) * math.sin(slope / 2),
                math.cos(a / 2) * math.sin(slope / 2),
                math.sin(a / 2) * math.cos(slope / 2),
            )
            geom(
                obj,
                "box",
                (r * x, r * y, z),
                (depth, (r + h * math.sin(slope)) * math.tan(math.pi / n) * 1.01, h),
                tint,
                weight,
                quat=rot,
            )

        radius = (top + bottom) / 2
        half = height / (2 * math.cos(tilt))
        panel(radius, height / 2, 0.0013, half, color, mass * 0.65 / n)
        if cup:
            panel(radius - 0.00135, height / 2, 0.00015, half, CREAM)
            panel(bottom + 0.0005, 0.003, 0.0016, 0.0028, CREAM)
        else:
            panel(top + 0.00135, height / 2, 0.00045, 0.0045, ".68 .22 .58 1", slope=0)
        rim = CREAM if cup else ".71 .26 .62 1"
        b = a + 2 * math.pi / n
        geom(
            obj,
            "capsule",
            (0, 0, 0),
            (0.002 if cup else 0.0015,),
            rim,
            0,
            fromto=vec(
                top * x, top * y, height, top * math.cos(b), top * math.sin(b), height
            ),
        ).attrib.pop("pos")


def environment():
    xml = ET.parse(FIXTURE / "environment.xml")
    world = xml.find("worldbody")
    floor = xml.find(".//material[@name='floor']")
    floor.attrib.pop("texture")
    floor.set("rgba", ".56 .54 .49 1")
    floor.set("reflectance", "0")
    floor.set("specular", ".06")
    vessel(
        body(world, "cap", 0.245, -0.094, 0.0004), 0.033, 0.033, 0.012, PURPLE, 0.009
    )
    pill = body(world, "pill", 0.247, -0.092, 0.0095)
    geom(
        pill,
        "capsule",
        (0, 0, 0),
        (0.0055,),
        ".27 .098 .045 1",
        0.001,
        fromto="-.007 -.003 0 .007 .003 0",
        condim="6",
    ).attrib.pop("pos")
    vessel(
        body(world, "cup", 0.251, 0.044, 0.0004), 0.032, 0.046, 0.102, RED, 0.016, True
    )
    return xml


import scene

native_arm = scene.simulated_arm_model


def fingers(urdf):
    src, board = native_arm(urdf)
    xml = ET.parse(src)
    xml.find("compiler").set("meshdir", str(src.parent))
    for b in xml.iter("body"):
        b.set("gravcomp", "1")
    for name, link, xyz, quat in [
        ("fixed_pad", "gripper_link", "-.00728 .00085 -.11568", "0 0 1 0"),
        (
            "moving_pad",
            "moving_jaw_so101_v1_link",
            "-.01448 -.09228 .01795",
            "0 0 -.707107 .707107",
        ),
    ]:
        ET.SubElement(
            xml.find(f".//body[@name='{link}']"),
            "geom",
            name=name,
            type="box",
            pos=xyz,
            quat=quat,
            size=".002 .009 .0095",
            mass=".001",
            rgba=".08 .12 .16 1",
            friction="1.5 .004 .0001",
            condim="6",
            solref=".012 1",
            priority="2",
        )
    path = Path.cwd() / "pads.xml"
    xml.write(path)
    return path, board


def build_scene(configs, settings):
    path = Path.cwd() / "tabletop.xml"
    environment().write(path)
    scene.simulated_arm_model = fingers
    configs["arm"].simulation_model.initial_joint_positions_radians = [
        0,
        -0.82,
        0.32,
        0.46,
        0,
    ]
    model, data = native_build(
        configs, settings.model_copy(update={"environment": path})
    )
    model.opt.impratio = 100
    model.opt.noslip_iterations = 4
    return model, data


def overview(configs):
    cam = native_camera(configs)
    cam.lookat[:] = [0.158, -0.026, 0.069]
    cam.distance = 0.56
    cam.azimuth = 132
    cam.elevation = -42
    return cam


import json, os, time

native_serve = run.serve_plants


def monitored(model, data, arms, socket_directory, *, after_step):
    directory = socket_directory.parent
    path = directory / "objects.json"
    temp = directory / "objects.tmp"
    pill = model.body("pill").id
    cup = model.body("cup").id
    pads = {model.geom("arm_" + side + "_pad").id for side in ("fixed", "moving")}
    cam = run.mujoco.MjvCamera()
    cam.azimuth = 90
    cam.elevation = -89.9
    cam.distance = 0.265
    last = 0
    picture = 0
    renderer = None

    def tick():
        nonlocal last, picture, renderer
        after_step()
        now = time.monotonic()
        if now - last < 0.05:
            return
        last = now
        touches = set()
        for a, b in data.contact.geom:
            if model.geom_bodyid[a] == pill:
                touches.add(int(b))
            if model.geom_bodyid[b] == pill:
                touches.add(int(a))
        measurement = dict(
            launcher=os.getppid(),
            stamp=now,
            held=pads <= touches,
            cup_contact=any(model.geom_bodyid[g] == cup for g in touches),
            upright=float(data.xmat[cup, 8]),
            axis=data.geom(model.body("pill").geomadr[0])
            .xmat.reshape(3, 3)[:, 2]
            .tolist(),
            **{name: data.body(name).xpos.tolist() for name in ("cap", "cup", "pill")},
        )
        temp.write_text(json.dumps(measurement))
        temp.replace(path)
        if (
            now - picture > 0.5
            and measurement["cup_contact"]
            and not measurement["held"]
        ):
            picture = now
            if renderer is None:
                renderer = run.mujoco.Renderer(model, 240, 320)
            cam.lookat[:] = data.xpos[cup]
            renderer.update_scene(run.camera_snapshot(model, data), camera=cam)
            dest = directory / "cup.tmp"
            run.Image.fromarray(renderer.render()).save(dest, format="JPEG", quality=92)
            dest.replace(directory / "cup.jpg")

    try:
        native_serve(model, data, arms, socket_directory, after_step=tick)
    finally:
        if renderer:
            renderer.close()


native_build, native_camera = run.build_scene, run.overview_camera
if __name__ == "__main__":
    run.serve_plants = monitored
    run.build_scene = build_scene
    run.overview_camera = overview
    run.command_line()
