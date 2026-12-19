"""Re-render observed positions from the stock arm under studio lighting."""

import itertools
import json
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from movement import ORIGIN, SPAN, mj, model_path
from music import soundtrack
from score import interp
from video import FPS, H, W, encode

INK = "#0b1121"
TEXT = "#f5f5fc"
MUTED = "#abb6ce"
ORANGE = "#ff865f"
CYAN = "#52f2d4"
SIZE = 1440, 900


@lru_cache
def font(size, face=2):
    return ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, index=face)


def dot(draw, x, y, r, color):
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def replay_model():
    # Visual additions affect only this separate playback model.
    spec = mj.MjSpec.from_file(str(model_path()))
    world = spec.worldbody
    world.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE,
        pos=[0, 0, -0.0025],
        size=[0, 0, 0.05],
        rgba=[0.12, 0.15, 0.245, 1],
    )
    world.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[-0.32, 0, 0.45],
        size=[0.01, 2, 0.6],
        rgba=[0.115, 0.14, 0.25, 1],
    )
    world.add_geom(
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.02, 0, -0.01],
        size=[0.112, 0.009, 0],
        rgba=[0.18, 0.23, 0.36, 1],
    )
    for pos, light in [
        ([0.8, -0.6, 1.2], [0.51, 0.49, 0.49]),
        ([-0.2, 0.65, 0.9], [0.15, 0.28, 0.48]),
    ]:
        world.add_light(
            type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=pos,
            dir=-np.array(pos),
            diffuse=light,
            specular=[0.35, 0.35, 0.4],
            castshadow=True,
        )
    model = spec.compile()
    model.vis.headlight.ambient[:] = [0.34, 0.37, 0.41]
    model.vis.headlight.diffuse[:] = [0.23, 0.23, 0.26]
    model.vis.headlight.specular[:] = [0.2, 0.2, 0.2]
    model.stat.extent = 0.7
    model.vis.quality.shadowsize = 1536
    model.vis.global_.orthographic = 1
    model.vis.global_.fovy = 24.8
    camera = mj.MjvCamera()
    camera.azimuth = 148
    camera.elevation = -11
    camera.lookat[:] = [0.17, 0, 0.177]
    camera.distance = 0.95
    camera.orthographic = 1
    return model, camera


def pixels(camera, xyz):
    x = np.cross(camera.forward, camera.up)
    rel = xyz - camera.pos
    pix = H / (camera.frustum_top - camera.frustum_bottom)
    return np.column_stack([W / 2 + pix * (rel @ x), H / 2 - pix * (rel @ camera.up)])


def arm_frame(renderer, model, data, camera, pose, trail):
    data.qpos[:] = pose
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    screen = Image.fromarray(renderer.render())
    cam = mj.mjv_averageCamera(*renderer.scene.camera)
    trace = pixels(cam, trail)
    draw = ImageDraw.Draw(screen, "RGBA")
    for i, (a, b) in enumerate(itertools.pairwise(trace)):
        alpha = (i + 1) / len(trace)
        draw.line(
            [tuple(a), tuple(b)],
            fill=(82, 242, 212, round(alpha * 209)),
            width=round(1 + alpha * 5),
        )
    x, y = trace[-1]
    dot(draw, x, y, 14, (82, 242, 212, 45))
    draw.ellipse((x - 11, y - 11, x + 11, y + 11), outline=CYAN, width=2)
    dot(draw, x, y, 5, CYAN)
    return screen


def layout(metrics, series):
    canvas = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(canvas)
    for i in range(3):
        x = 64 + i * 10
        draw.arc(
            (x, 33, x + 42, 75), 90, 270, fill=["#385870", "#508da2", CYAN][i], width=4
        )
    dot(draw, 108, 54, 8, ORANGE)
    draw.text((140, 53), "Motion echo", fill=TEXT, font=font(46, 0), anchor="lm")
    draw.text(
        (1376, 54),
        "SO-101    /    RUA + MuJoCo",
        font=font(23),
        fill=MUTED,
        anchor="rm",
    )
    draw.line((64, 98, 1376, 98), fill="#30394e", width=2)
    tracked = f"{metrics['detected']} of {metrics['source_frames']} frames tracked"
    for x, label, description, color in [
        (64, "Source video", tracked, ORANGE),
        (736, "Measured arm", "50 Hz joint replay", CYAN),
    ]:
        dot(draw, x + 8, 133, 7, color)
        draw.text((x + 28, 132), label, font=font(26), fill=TEXT, anchor="lm")
        draw.text((x + W, 132), description, font=font(19, 5), fill=MUTED, anchor="rm")
    seconds = metrics["duration_s"]
    # Pre-draw traces at high resolution for clean lines even when the curves almost overlap.
    x0, x1 = 198, 875
    draw.text((64, 710), "Lateral", font=font(20), fill=TEXT, anchor="lm")
    draw.text((64, 793), "Height", font=font(20), fill=TEXT, anchor="lm")
    for x in np.linspace(x0, x1, 7):
        draw.line((x, 669, x, 835), fill="#202b40", width=1)
        v = seconds * (x - x0) / (x1 - x0)
        draw.text(
            (x, 851),
            f"{v:g} s" if abs(v - round(v)) < 0.001 else f"{v:.1f} s",
            anchor="mm",
            font=font(16, 5),
            fill=MUTED,
        )
    plot = Image.new("RGBA", (3 * (x1 - x0 + 20), 3 * 184))
    d = ImageDraw.Draw(plot)
    ticks = x0 + (x1 - x0) * series[:, 0] / seconds
    curves = []
    for axis, cy in enumerate((710, 793)):
        draw.line((x0, cy, x1, cy), fill="#3c455b", width=1)
        for kind, color, width in [(1, ORANGE, 14), (3, CYAN, 7)]:
            y = cy - 39 * (series[:, kind + axis] - ORIGIN[axis]) / SPAN[axis]
            curves.append(y)
            d.line(
                list(zip((ticks - x0 + 10) * 3, (y - 659) * 3)),
                fill=color,
                width=width,
                joint="curve",
            )
    plot = plot.resize((x1 - x0 + 20, 184), Image.Resampling.LANCZOS)
    canvas.paste(plot, (x0 - 10, 659), plot)
    draw.line((938, 679, 938, 849), fill="#30394e", width=2)
    error = metrics["timing_mae_ms"]
    timing = "—" if error is None else f"{error:.0f} ms"
    for x, title, value in [
        (990, "Timing MAE", timing),
        (1205, "Planar RMSE", f"{metrics['planar_rmse_mm']:.1f} mm"),
    ]:
        draw.text((x, 690), title, font=font(20), fill=MUTED, anchor="lm")
        draw.text((x, 737), value, font=font(36, 0), fill=TEXT, anchor="lm")
    n, m = metrics["matched"], metrics["source_crossings"]
    draw.text(
        (990, 795),
        f"{n} of {m} crossings matched",
        font=font(21),
        fill=CYAN,
        anchor="lm",
    )
    return canvas, ticks, curves


def composite(base, source, robot, ticks, curves, n, metrics):
    image = base.copy()
    image.paste(source, (64, 165))
    image.paste(robot, (736, 165))
    draw = ImageDraw.Draw(image)
    t = n / FPS
    total = metrics["duration_s"]
    draw.text(
        (720, 55),
        f"{t:05.2f}  /  {total:05.2f} s",
        font=ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 22),
        fill=TEXT,
        anchor="mm",
    )
    x = ticks[n]
    draw.line((x, 672, x, 833), fill="#b5c0d6", width=2)
    for i, curve in enumerate(curves):
        dot(draw, x, curve[n], 6 if i % 2 == 0 else 4, ORANGE if i % 2 == 0 else CYAN)
    seen = [
        event
        for event in metrics["crossings"]
        if event["error_ms"] is not None
        and max(event["source_s"], event["measured_s"]) <= t
    ]
    message = "Comparing horizontal and vertical motion"
    if seen:
        last = seen[-1]
        delta = last["error_ms"]
        message = f"Last pass   /   {last['direction']}   /   {abs(delta):.0f} ms {'late' if delta > 0 else 'early'}"
    draw.text((990, 833), message, fill=MUTED, font=font(18, 5), anchor="lm")
    return image


def render(folder, raw, *, music=False, still_only=False):
    metrics = json.loads((folder / "metrics.json").read_text())
    series = np.loadtxt(folder / "comparison.csv", delimiter=",", skiprows=1)
    feedback = np.loadtxt(folder / "measured.csv", delimiter=",", skiprows=1)
    if len(raw) != len(series):
        raise ValueError("Source length does not match trial.")
    measured = interp(series[:, 0], feedback[:, 0], feedback[:, 1:])
    model, camera = replay_model()
    data = mj.MjData(model)
    base, ticks, curves = layout(metrics, series)
    # Select a frame with motion, after the opening, for the still.
    mid = np.arange(len(raw) // 3, len(raw) * 5 // 6)
    hero = int(mid[np.argmax(series[mid, 1] + 0.35 * series[mid, 2])])
    with mj.Renderer(model, H, W) as renderer:

        def frame(n):
            trace = measured[max(0, n - 40) : n + 1, 6:]
            robot = arm_frame(renderer, model, data, camera, measured[n, :6], trace)
            return composite(
                base, Image.fromarray(raw[n]), robot, ticks, curves, n, metrics
            )

        frame(hero).save(folder / "preview.png")
        if still_only:
            return
        print("Rendering measured motion locally…", flush=True)
        audio = folder / "music.wav" if music else None
        if audio:
            soundtrack(audio, metrics)
        with encode(folder / "preview.mp4", SIZE, audio=audio) as write:
            for i in range(len(raw)):
                write(frame(i))
    print(folder / "preview.mp4", flush=True)
