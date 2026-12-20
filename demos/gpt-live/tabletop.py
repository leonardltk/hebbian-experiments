"""Open containers and a loose capsule for the native SO-101 fixture."""

import math
import flight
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
    # A thicker base keeps fast impacts from crossing the floor in one step.
    far = obj.get("name") == "far_cup"
    horizontal = flight.CUP_WIDTH_SCALE if far else 1.0
    vertical = flight.CUP_HEIGHT_SCALE if far else 1.0
    half_base = flight.BASE_HEIGHT / 2 if far else 0.0015
    tilt = math.atan2(top - bottom, height)
    floor = geom(
        obj,
        "cylinder",
        (0, 0, half_base),
        (bottom, half_base),
        CREAM if cup else color,
        mass * 0.35,
    )
    if far:
        floor.set("name", "cup2_base")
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
        # Keep the second cup walls off the floor. Its solid base supports the cup.
        trim = 0.001 * vertical if far else 0
        panel(
            radius,
            height / 2 + trim,
            0.0013 * horizontal,
            half - trim,
            color,
            mass * 0.65 / n,
        )
        if cup:
            panel(
                radius - 0.00135 * horizontal,
                height / 2,
                0.00015 * horizontal,
                half,
                CREAM,
            )
            panel(
                bottom + 0.0005 * horizontal,
                0.003 * vertical,
                0.0016 * horizontal,
                0.0028 * vertical,
                CREAM,
            )
        else:
            panel(top + 0.00135, height / 2, 0.00045, 0.0045, ".68 .22 .58 1", slope=0)
        rim = CREAM if cup else ".71 .26 .62 1"
        b = a + 2 * math.pi / n
        geom(
            obj,
            "capsule",
            (0, 0, 0),
            (0.002 * horizontal if cup else 0.0015,),
            rim,
            0,
            fromto=vec(
                top * x, top * y, height, top * math.cos(b), top * math.sin(b), height
            ),
        ).attrib.pop("pos")


def environment(*, drop_only=False, with_cap=False):
    xml = ET.parse(FIXTURE / "environment.xml")
    ET.SubElement(xml.getroot(), "size", memory="64M")
    world = xml.find("worldbody")
    floor = xml.find(".//material[@name='floor']")
    floor.attrib.pop("texture")
    floor.set("rgba", ".56 .54 .49 1")
    floor.set("reflectance", "0")
    floor.set("specular", ".06")
    if drop_only:
        # A purely visual tabletop guide for the nominal closed-grip arc.
        # Each dot is massless and excluded from collision detection.
        dx, dy = flight.CUP_XY[0] - flight.PAN_AXIS_X, flight.CUP_XY[1]
        for i in range(45):
            angle = (
                flight.PAN_LIMITS[0]
                + i * (flight.PAN_LIMITS[1] - flight.PAN_LIMITS[0]) / 44
            )
            x = flight.PAN_AXIS_X + dx * math.cos(angle) + dy * math.sin(angle)
            y = dy * math.cos(angle) - dx * math.sin(angle)
            endpoint = i in (0, 44)
            geom(
                world,
                "cylinder",
                (x, y, 0.0002),
                (0.0075 if endpoint else 0.0021, 0.00015),
                ".045 .23 .24 1" if endpoint else ".16 .27 .27 .68",
                0,
            )
    else:
        vessel(
            body(world, "cap", 0.245, -0.094, 0.0004),
            0.033,
            0.033,
            0.012,
            PURPLE,
            0.009,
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
        name="capsule",
        condim="6",
    ).attrib.pop("pos")
    if with_cap:
        import copy

        vessel(
            ET.SubElement(world, "body", name="cap", pos=".048 .117 0"),
            0.038,
            0.038,
            0.010,
            PURPLE,
            0.02,
        )
        pill.set("pos", vec(0.032, 0.117, 0.009))
        pill.find("geom").set("fromto", "0 -.0076 0 0 .0076 0")
        spare = copy.deepcopy(pill)
        spare.set("name", "spare")
        spare.set("pos", vec(0.064, 0.117, 0.009))
        spare.find("freejoint").set("name", "spare_pose")
        spare.find("geom").set("name", "capsule2")
        world.append(spare)
    if not drop_only:
        vessel(
            body(world, "cup", 0.251, 0.044, 0.0004),
            0.032,
            0.046,
            0.102,
            RED,
            0.016,
            True,
        )
    vessel(
        body(world, "far_cup", *flight.CUP_XY, 0.0004),
        flight.BASE_RADIUS,
        flight.RIM_RADIUS,
        flight.RIM_HEIGHT,
        ".025 .45 .54 1",
        0.065,
        True,
    )
    # At 2.6 m/s the generic 12 ms soft contact can penetrate the entire
    # cup floor. Resolve only this impact faster. Keep both grip contacts,
    # the free trajectory, vessel mass and friction unchanged.
    contact = ET.SubElement(xml.getroot(), "contact")
    ET.SubElement(
        contact,
        "pair",
        geom1="capsule",
        geom2="cup2_base",
        condim="6",
        friction=".85 .85 .002 .0001 .0001",
        solref=".003 1",
    )
    # Non-colliding markers show the measured trajectory, including misses.
    for i in range(26):
        dot = ET.SubElement(world, "body", name=f"trace{i}", mocap="true", pos="0 0 -1")
        geom(dot, "sphere", (0, 0, 0), (0.0048,), "1 .66 .05 1", 0)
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


def build_scene(configs, settings, *, drop_only=False, with_cap=False):

    path = Path.cwd() / "tabletop.xml"
    environment(drop_only=drop_only, with_cap=with_cap).write(path)
    previous = scene.simulated_arm_model
    scene.simulated_arm_model = fingers
    configs["arm"].simulation_model.initial_joint_positions_radians = [
        0,
        -0.82,
        0.32,
        0.46,
        0,
    ]
    try:
        model, data = native_build(
            configs, settings.model_copy(update={"environment": path})
        )
    finally:
        scene.simulated_arm_model = previous
    model.opt.impratio = 100
    model.opt.noslip_iterations = 4
    return model, data


def overview(configs):
    cam = native_camera(configs)
    cam.lookat[:] = [0.11, 0.09, 0.15]
    cam.distance = 0.82
    cam.azimuth = 180
    cam.elevation = -26
    return cam


import json, os, time

native_serve = run.serve_plants


def restore_objects(model, data):
    """Reset only the loose bodies. The arm stays under controller ownership."""
    for name in ("pill_pose", "cap_pose", "cup_pose", "far_cup_pose"):
        joint = data.joint(name)
        start = model.joint(name).qposadr[0]
        joint.qpos[:] = model.qpos0[start : start + 7]
        joint.qvel[:] = 0
        joint.qacc_warmstart[:] = 0
    run.mujoco.mj_forward(model, data)


TRACE_MIN_HEIGHT = flight.RIM_HEIGHT - 0.012


def monitored(model, data, arms, socket_directory, *, after_step):
    directory = socket_directory.parent
    path = directory / "objects.json"
    temp = directory / "objects.tmp"
    pill = model.body("pill").id
    cup = model.body("cup").id
    far_cup = model.body("far_cup").id
    pads = {model.geom("arm_" + side + "_pad").id for side in ("fixed", "moving")}
    cam = run.mujoco.MjvCamera()
    cam.azimuth = 90
    cam.elevation = -89.9
    cam.distance = 0.265
    last = 0
    picture = 0
    renderer = None

    request = directory / "reset.request"
    reset_id = None

    flight = []
    release = None
    jaw_time = None
    ids = [model.body_mocapid[model.body(f"trace{i}").id] for i in range(26)]

    def tick():
        nonlocal last, picture, renderer, reset_id
        nonlocal release, jaw_time
        after_step()
        now = time.monotonic()
        if (
            jaw_time is None
            and (not release or data.time - release["time"] > 0.55)
            and now - last < 0.05
        ):
            return
        if request.exists():
            try:
                token = request.read_text()
                request.unlink()
            except FileNotFoundError:
                return
            release = jaw_time = None
            flight.clear()
            data.mocap_pos[ids] = [0, 0, -1]
            restore_objects(model, data)
            reset_id = token
        touches = set()
        for a, b in data.contact.geom:
            if model.geom_bodyid[a] == pill:
                touches.add(int(b))
            if model.geom_bodyid[b] == pill:
                touches.add(int(a))
        # Observe contact loss. Only the joint controller drives the throw.
        joint = data.joint("pill_pose")
        if pads <= touches and joint.qpos[2] > 0.11:
            if jaw_time is None:
                flight.clear()
                release = None
                data.mocap_pos[ids] = [0, 0, -1]
            jaw_time = data.time
        elif jaw_time is not None:
            if not pads.intersection(touches) and joint.qpos[2] > 0.10:
                release = dict(
                    stamp=now,
                    xyz=joint.qpos[:3].tolist(),
                    velocity=joint.qvel[:3].tolist(),
                    time=data.time,
                )
                jaw_time = None
            elif data.time - jaw_time > 0.22 or joint.qpos[2] < 0.10:
                jaw_time = None
        if release and data.time - release["time"] < 0.54 and len(flight) < len(ids):
            i = len(flight)
            if data.time - release["time"] >= i * 0.02 and (
                not flight or flight[-1][2] > TRACE_MIN_HEIGHT
            ):
                xyz = data.joint("pill_pose").qpos[:3].tolist()
                data.mocap_pos[ids[i]] = xyz
                flight.append(xyz)
        if now - last < 0.025:
            return
        last = now
        measurement = dict(
            release=release,
            flight=flight,
            launcher=os.getppid(),
            reset_id=reset_id,
            stamp=now,
            held=pads <= touches,
            cup_contact=any(model.geom_bodyid[g] == cup for g in touches),
            far_contact=any(model.geom_bodyid[g] == far_cup for g in touches),
            far_upright=float(data.xmat[far_cup, 8]),
            upright=float(data.xmat[cup, 8]),
            axis=data.geom(model.body("pill").geomadr[0])
            .xmat.reshape(3, 3)[:, 2]
            .tolist(),
            **{
                name: data.body(name).xpos.tolist()
                for name in ("cap", "cup", "pill", "far_cup")
            },
        )
        temp.write_text(json.dumps(measurement))
        temp.replace(path)
        if (
            now - picture > 0.5
            and (measurement["cup_contact"] or measurement["far_contact"])
            and not measurement["held"]
        ):
            picture = now
            if renderer is None:
                renderer = run.mujoco.Renderer(model, 240, 320)
            cam.distance = 0.185 if measurement["far_contact"] else 0.265
            cam.lookat[:] = data.xpos[far_cup if measurement["far_contact"] else cup]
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
