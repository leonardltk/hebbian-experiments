"""Handwriting plant. The arm follows polyline strokes. Ink requires a real contact."""

from itertools import pairwise

from bench import ET, Drive, compile_model, model_xml, np, table

PLANE = 0.012
RADIUS = 0.0013
LENGTH = 0.042
ORIGIN = (0.167, -0.041)


def pen_model():
    tree = model_xml()
    w = table(tree)
    ET.SubElement(
        w,
        "geom",
        name="paper",
        type="box",
        size=".054 .076 .006",
        pos=".20 0 .006",
        rgba=".99 .97 .89 1",
    )
    hand = w.find(".//body[@name='gripper_frame_link']")
    ET.SubElement(
        hand,
        "geom",
        name="barrel",
        type="capsule",
        fromto="0 0 -.025 0 0 .039",
        size=".004",
        rgba=".94 .31 .09 1",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        hand,
        "geom",
        name="nib",
        type="sphere",
        size=str(RADIUS),
        pos=f"0 0 {LENGTH}",
        rgba=".04 .12 .2 1",
        solref=".010 1",
        solimp=".6 .8 .001",
        friction=".05 .0001 .0001",
        priority="2",
    )
    return compile_model(tree)


def target(point, up):
    x, y = point
    return [
        ORIGIN[0] + y * 0.001,
        ORIGIN[1] + x * 0.001,
        PLANE + RADIUS + (0.006 if up else -0.0007),
        0.04,
    ]


class Pen(Drive):
    def __init__(self, model, strokes):
        self.pair = {model.geom("nib").id, model.geom("paper").id}
        self.ink = []
        self.last_contact = False
        self.path = []
        super().__init__(model, target(strokes[0][0], True), reach=LENGTH)
        self.move(self.last, 0.12)
        for stroke in strokes:
            self.move(
                target(stroke[0], True),
                0.21
                + np.linalg.norm(self.last[:2] - target(stroke[0], True)[:2]) / 0.090,
            )
            self.move(target(stroke[0], False), 0.16)
            self.move(self.last, 0.035)
            for a, b in pairwise(stroke):
                self.move(
                    target(b, False),
                    max(0.050, np.linalg.norm(np.subtract(b, a)) / 0.060 * 0.001),
                    smooth=False,
                )
            self.move(self.last, 0.05)
            self.move(target(stroke[-1], True), 0.16)
        self.move(self.last, 0.12)

    def sample(self):
        # mj_step reports pre-integration geometry, time shifted by one dt.
        pos = self.d.geom("nib").xpos
        xyz = (
            np.array([pos[1] - ORIGIN[1], pos[0] - ORIGIN[0], pos[2] - PLANE - RADIUS])
            * 1000
        )
        down = any(
            {c.geom1, c.geom2} == self.pair and c.dist <= 0 for c in self.d.contact
        )
        if down:
            if not self.last_contact:
                self.ink.append([])
            self.ink[-1].append(xyz[:2].round(4).tolist())
        self.last_contact = down
        if self.steps % 4 == 0:
            self.path.append(xyz)
            self.trace.append(
                [
                    round(self.d.time, 4),
                    self.d.qpos.round(7).tolist(),
                    xyz.round(4).tolist(),
                    down,
                ]
            )

    def sense(self, seed, noise=0.12):
        """100 Hz, calibrated coordinates at the tip. No contact or clock labels."""
        p = np.array(self.path)
        return (
            (p + np.random.default_rng(seed).normal(0, noise, p.shape))
            .round(1)
            .tolist()
        )
