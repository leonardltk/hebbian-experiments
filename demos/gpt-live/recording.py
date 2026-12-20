"""Time-aligned sparse video and telemetry from the same MuJoCo ticks."""

import json
from PIL import Image, ImageDraw
import numpy as np


def sample(arena, samples, result):
    m = arena.m
    pi = int(m.joint("pill_pose").qposadr[0])
    vi = int(m.joint("pill_pose").dofadr[0])
    pads = [m.geom("arm_" + s + "_pad").id for s in ("fixed", "moving")]
    times = np.array([r[0] for r in samples])
    ids = set(np.linspace(0, len(times) - 1, 7, dtype=int))
    for t in (
        result["peak_ms"] / 1000,
        result["opening_ms"] / 1000 if result["opening_ms"] is not None else None,
        result["grip_ms"] / 1000 if result["grip_ms"] is not None else None,
        result["clear_s"],
    ):
        if t is not None:
            for offset in (-0.025, 0, 0.025):
                ids.add(int(np.argmin(abs(times - t - offset))))
    if result["clear_s"]:
        air = [i for i, s in enumerate(samples) if s[0] >= result["clear_s"]]
        landing = next((i for i in air if samples[i][3]), air[-1])
        ids.update(np.linspace(air[0], landing, 5, dtype=int))
    selected = []
    for i in sorted(ids):
        t, q, v, c, _, ctrl = samples[i]
        selected.append(
            (
                q,
                [
                    round(t * 1000),
                    q[-6:].round(4).tolist(),
                    v[-6:].round(4).tolist(),
                    [int(g in c) for g in pads],
                    q[pi : pi + 3].round(5).tolist(),
                    v[vi : vi + 3].round(4).tolist(),
                    round(float(ctrl[-1]), 4),
                ],
            )
        )
    return selected


def write_signals(folder, n, selected):
    folder.mkdir(exist_ok=True)
    tmp = folder / f"{n}.tmp"
    tmp.write_text(
        json.dumps(dict(n=n, samples=[row for _, row in selected]), allow_nan=False)
    )
    tmp.replace(folder / f"{n}.json")


def sheet(folder, n, selected, arena, renderer, cam, mj):
    out = Image.new("RGB", (4 * 288, 234 * ((len(selected) + 3) // 4)), "#182625")
    draw = ImageDraw.Draw(out)
    d = arena.d
    d.mocap_pos[:] = [0, 0, -1]
    for i, (q, row) in enumerate(selected):
        d.qpos[:] = q
        mj.mj_forward(arena.m, d)
        renderer.update_scene(d, camera=cam)
        x, y = (i % 4) * 288, (i // 4) * 234
        out.paste(Image.fromarray(renderer.render()).resize((288, 216)), (x, y))
        draw.text((x + 6, y + 218), f"#{n}   {row[0]} ms", fill="white")
    tmp = folder / f"{n}.part"
    out.save(tmp, format="JPEG", quality=89)
    tmp.replace(folder / f"{n}.jpg")
