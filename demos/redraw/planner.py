"""Plan joint paths for the pinned mounted-marker model only. No motion here."""

import itertools
import os
import sys
import tempfile
from contextlib import chdir
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "experiments"))
os.environ["DRAW_OUTPUT"] = str(HERE / "artifacts")
os.environ.pop("DRAW_PICKUP", None)
import drawing_scene as drawing
from so101_model import ASSET_DIRECTORY, So101MujocoModelPin

mj = drawing.mujoco
NIB_PLANE = 14.5  # paper at 12 + 2.5 mm sphere
TRAVEL = NIB_PLANE + 13
TOUCH = NIB_PLANE - 1.4  # small preload on the compliant simulated servos
TILT = 1.285


class Planner:
    def __init__(self):
        pin = So101MujocoModelPin.load()
        if not pin.model_path.is_file():
            raise ValueError("missing pinned model, no fetching")
        with tempfile.TemporaryDirectory(dir=HERE) as folder, chdir(folder):
            xml, _ = drawing.drawing_model(ASSET_DIRECTORY / pin.urdf)
            self.model = mj.MjModel.from_xml_path(str(xml))
        self.data = mj.MjData(self.model)
        self.names = [self.model.joint(i).name for i in range(5)]
        self.nib_id = self.model.geom("nib").id

    def goal(self, point, height):
        x, y = point
        if not (abs(x) <= 77 and abs(y) <= 45 and TOUCH <= height <= TRAVEL):
            raise ValueError("outside drawing envelope")
        target = np.array([230 - y, -x, height]) / 1000
        # The loaded marker deflects radially outwards under contact.
        if height == TOUCH:
            radial = target[:2] - [0.0388353, 0]
            target[:2] -= 0.0013 * radial / np.linalg.norm(radial)
        q = self.data.qpos
        q[:5] = [0, -0.6, 0.67, TILT - 0.07, 0]
        jac = np.empty((3, self.model.nv))
        for _ in range(16):
            mj.mj_fwdPosition(self.model, self.data)
            err = target - self.data.geom(self.nib_id).xpos
            if np.linalg.norm(err) < 1e-7:
                break
            mj.mj_jacGeom(self.model, self.data, jac, None, self.nib_id)
            # Fixed roll and sum of the three parallel pitch axes.
            jac[:, 1:3] -= jac[:, 3:4]
            q[:3] += np.linalg.solve(jac[:, :3], err)
            q[3] = TILT - q[1] - q[2]
        else:
            raise ValueError(f"unreachable nib pose {target}")
        lo, hi = self.model.jnt_range[:5].T
        if not np.all((q[:5] >= lo + 0.012) & (q[:5] <= hi - 0.012)):
            raise ValueError(f"joint limit at {target} with {q}")
        return q[:5].copy().tolist()

    def plan(self, strokes):
        if not 1 <= len(strokes) <= 12:
            raise ValueError("expected 1 to 12 strokes")
        moves = []
        for stroke in strokes:
            xy = np.asarray(stroke, float)
            if (
                xy.ndim != 2
                or xy.shape[1] != 2
                or not 3 <= len(xy) <= 600
                or not np.isfinite(xy).all()
                or np.max(np.linalg.norm(np.diff(xy, axis=0), axis=1)) > 9
            ):
                raise ValueError("invalid stroke")
            path = [self.goal(p, TOUCH) for p in simplify(xy)]
            moves.extend(
                [
                    ("approach", [self.goal(xy[0], TRAVEL)], 0.72),
                    ("lower", [self.goal(xy[0], NIB_PLANE + 3)], 0.29),
                    ("press", [path[0]], 0.085),
                    *trace_moves(path),
                    ("lift", [self.goal(xy[-1], TRAVEL)], 0.32),
                ]
            )
        park = self.goal([72, 25], TRAVEL)
        park[0] = 0.85  # swing clear of the drawing at travel height
        moves.append(("park", [park], 0.72))
        return moves


def simplify(xy):
    # Bound both chord error and length for joint-space interpolation.
    keep = {0, len(xy) - 1}
    spans = [(0, len(xy) - 1)]
    while spans:
        a, b = spans.pop()
        if b <= a + 1:
            continue
        u = xy[b] - xy[a]
        vs = xy[a + 1 : b] - xy[a]
        t = np.clip(vs @ u / max(u @ u, 1e-12), 0, 1)
        d = np.linalg.norm(vs - np.outer(t, u), axis=1)
        if np.max(d) > 0.54:
            j = a + 1 + int(np.argmax(d))
        elif np.linalg.norm(u) > 10:
            j = (a + b) // 2
        else:
            continue
        spans.extend([(a, j), (j, b)])
        keep.add(j)
    return xy[sorted(keep)]


def trace_moves(path):
    """Settle at hard corners without lifting. RUA rejects pass-through reversals."""
    delta = np.diff(path, axis=0)
    first = 1
    for j, (a, b) in enumerate(itertools.pairwise(delta), 1):
        if a @ b <= 0.15 * np.linalg.norm(a) * np.linalg.norm(b) or not np.any(
            a * b > 1e-9
        ):
            yield "trace", path[first : j + 1], 0.38
            first = j + 1
    yield "trace", path[first:], 0.38
