"""Rerender measured joint samples and actual nib contacts without a running server."""

import argparse
import tempfile
from contextlib import chdir
from pathlib import Path

import numpy as np
from PIL import Image

from planner import HERE, drawing, mj  # isort: skip
from arm_config import ArmConfig
from settings import MujocoSettings

from score import measured


class Replay:
    def __init__(self, folder, live=False):
        self.rows = [] if live else measured(folder)
        self.times = [row[0] for row in self.rows]
        self.cursor = 0
        config = ArmConfig.model_validate_json((folder / "model.json").read_text())
        configs = {"arm": config}
        with tempfile.TemporaryDirectory(dir=HERE) as tmp, chdir(tmp):
            self.model, self.data = drawing.scene.build_scene(
                configs, MujocoSettings(environment=drawing.prepare())
            )
        self.cam = drawing.scene.overview_camera(configs)
        self.cam.lookat[:] = [0.23, 0, 0.045]
        self.cam.distance = 0.36
        self.cam.azimuth = 120
        self.cam.elevation = -29
        self.renderer = mj.Renderer(self.model, 480, 640, max_geom=12000)
        self.segments = []
        self.previous = None

    def advance(self, t):
        while self.cursor < len(self.rows) and self.times[self.cursor] <= t:
            _, xyz, down, _ = self.rows[self.cursor]
            if down:
                tip = np.array([*xyz[:2], drawing.PAPER[2] + 0.0001])
                if (
                    self.previous is None
                    or np.linalg.norm(tip - self.previous) > 0.00065
                ):
                    start = (
                        self.previous
                        if self.previous is not None
                        else tip - [1e-6, 0, 0]
                    )
                    self.segments.append((start, tip))
                    self.previous = tip
            else:
                self.previous = None
            self.cursor += 1
        row = self.rows[max(0, self.cursor - 1)]
        self.data.qpos[:] = row[3]
        mj.mj_forward(self.model, self.data)
        return row

    def render(self):
        self.renderer.update_scene(self.data, camera=self.cam)
        drawing.Ink.paint(self, self.renderer.scene)
        return Image.fromarray(self.renderer.render())

    def close(self):
        self.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--time", type=float, default=6.0)
    args = parser.parse_args()
    r = Replay(args.run.resolve())
    try:
        r.advance(args.time)
        sheet = Image.new("RGB", (4 * 320, 3 * 240))
        for i in range(12):
            r.cam.azimuth = i * 30
            shot = r.render()
            sheet.paste(shot.resize((320, 240)), (i % 4 * 320, i // 4 * 240))
        sheet.save(args.output)
    finally:
        r.close()
