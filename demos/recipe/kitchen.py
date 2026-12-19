"""Free-body sushi stack. Grasp, transport and release by simulated contact."""

from bench import ET, Drive, compile_model, model_xml, np, table

BINS = {
    "RICE": (0.167, 0.086),
    "NORI": (0.238, -0.086),
    "TUNA": (0.167, -0.086),
    "EGG": (0.238, 0.086),
}
COLORS = {
    "RICE": ".96 .9 .75",
    "TUNA": ".92 .18 .2",
    "NORI": ".06 .34 .22",
    "EGG": "1 .65 .04",
}
GOAL = (0.205, 0)
H = 0.020


def string(v):
    return " ".join(map(str, v))


def accent(body, kind, pos, size, color, **kwargs):
    ET.SubElement(
        body,
        "geom",
        type=kind,
        pos=string(pos),
        size=string(size),
        rgba=color + " 1",
        contype="0",
        conaffinity="0",
        mass="0",
        **kwargs,
    )


def garnish(body, name):
    # Visual details only. Physics always uses the same single rigid box.
    if name == "RICE":
        for i in range(-3, 4):
            for j in range(-5, 6):
                accent(
                    body,
                    "ellipsoid",
                    (0.003 * i, 0.0036 * j, 0.01),
                    (0.0012, 0.0016, 0.0005),
                    "1 .97 .89",
                )
        for side in [-1, 1]:
            for i in range(-2, 3):
                for j in range(-5, 6):
                    accent(
                        body,
                        "ellipsoid",
                        (0.012 * side, 0.0036 * j, 0.0035 * i),
                        (0.0004, 0.0016, 0.0012),
                        "1 .97 .89",
                    )
    if name == "TUNA":
        for i in range(-2, 3):
            accent(
                body,
                "box",
                (0, 0.007 * i, 0.01005),
                (0.012, 0.0007, 0.0001),
                "1 .58 .48",
                euler="0 0 .43",
            )
            for side in [-1, 1]:
                accent(
                    body,
                    "box",
                    (0.012 * side, 0.007 * i + 0.005 * side, 0),
                    (0.00012, 0.0007, 0.01),
                    "1 .58 .48",
                )
    if name == "NORI":
        for i in range(-5, 6):
            accent(
                body,
                "box",
                (0.002 * i, 0, 0.01004),
                (0.0003, 0.022, 0.0001),
                ".09 .42 .27",
            )
        for i in range(-3, 4):
            for side in [-1, 1]:
                accent(
                    body,
                    "box",
                    (0.012 * side, 0, 0.0025 * i),
                    (0.0001, 0.022, 0.00028),
                    ".08 .4 .26",
                )
    if name == "EGG":
        for i in range(-1, 2):
            for side in [-1, 1]:
                accent(
                    body,
                    "box",
                    (0.012 * side, 0, 0.005 * i),
                    (0.0001, 0.022, 0.0006),
                    "1 .83 .32",
                )


def kitchen():
    tree = model_xml()
    w = table(tree)
    for node in tree.iter("geom"):
        if "finger" in node.get("mesh", ""):
            node.set("friction", "1.7 .005 .0005")
            node.set("condim", "6")
            node.set("solref", ".006 1")
            node.set("priority", "2")
    for i, radius in enumerate([0.054, 0.051, 0.048, 0.038, 0.037]):
        color = [
            ".72 .55 .32",
            ".82 .80 .71",
            ".92 .91 .84",
            ".7 .65 .52",
            ".91 .88 .79",
        ][i]
        accent(w, "cylinder", (*GOAL, i * 0.000035), (radius, 0.000045), color)
    for name, xy in BINS.items():
        accent(w, "box", (*xy, 0.00004), (0.024, 0.031, 0.00004), ".18 .24 .27")
        accent(w, "box", (*xy, 0.0001), (0.020, 0.027, 0.00004), ".13 .19 .22")
        body = ET.SubElement(w, "body", name=name, pos=string((*xy, H / 2 + 0.0001)))
        ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="box",
            size=string((0.012, 0.022, H / 2)),
            mass=".018",
            rgba=COLORS[name] + " 1",
            solref=".007 1",
            friction="1 .005 .0001",
            condim="4",
        )
        garnish(body, name)
    return compile_model(tree)


class Cook(Drive):
    def __init__(self, model):
        super().__init__(model, [0.20, 0, 0.06, 0.43])
        self.task = "start"
        self.jaws = {
            model.body(k).id for k in ("gripper_link", "moving_jaw_so101_v1_link")
        }
        self.held = {k: 0 for k in BINS}
        self.max_lift = {k: 0 for k in BINS}
        self.carry_steps = {k: 0 for k in BINS}
        self.both_steps = {k: 0 for k in BINS}

    def positions(self):
        return {k: self.d.body(k).xpos.copy() for k in BINS}

    def sample(self):
        touched = {k: set() for k in BINS}
        for c in self.d.contact:
            if c.dist > 0:
                continue
            for i, j in [(c.geom1, c.geom2), (c.geom2, c.geom1)]:
                name = self.m.geom(i).name
                if name in BINS:
                    touched[name].add(int(self.m.geom_bodyid[j]))
        grip = []
        for k in BINS:
            if self.jaws <= touched[k]:
                grip.append(k)
                self.held[k] += 1
                self.max_lift[k] = max(
                    self.max_lift[k], float(self.d.body(k).xpos[2] - H / 2)
                )
            if self.task == k + " carry":
                self.carry_steps[k] += 1
                self.both_steps[k] += int(k in grip)
        if self.steps % 8 == 0:
            self.trace.append(
                [round(self.d.time, 4), self.task, self.d.qpos.round(7).tolist(), grip]
            )

    def pick(self, name, level, debug=False):
        x, y = BINS[name]
        a, b = GOAL
        # Offset the tool frame for the single moving finger.
        opened, closed = 0.43, 0.145
        offset = 0.007
        h = 0.005
        lift = 0.063

        def go(label, p, t):
            self.task = name + " " + label
            self.move(p, t)
            if debug:
                print(
                    label,
                    np.round(self.d.site("gripper_frame").xpos * 1000, 2),
                    round(self.d.qpos[5], 3),
                    np.round(self.d.body(name).xpos * 1000, 2),
                    self.trace[-1][-1],
                )

        go("approach", (x - offset - 0.003, y, lift, opened), 1.05)
        go("lower", (x - offset - 0.003, y, h, opened), 0.8)
        go("grasp", (x - offset, y, h, closed), 0.5)
        go("hold", self.last, 0.18)
        go("lift", (x - offset, y, lift, closed), 0.85)
        go("carry", (a - offset, b, lift, closed), 1.1)
        go("place", (a - offset, b, h + H * level + 0.0015, closed), 0.78)
        go("settle", self.last, 0.2)
        go("release", (a - offset - 0.002, b, h + H * level + 0.0015, opened), 0.5)
        go("withdraw", (a - offset - 0.002, b, lift, opened), 0.65)

    def execute(self, words):
        if len(words) != 3 or len(set(words)) != 3 or not set(words) <= set(BINS):
            raise ValueError("Expected three distinct stocked ingredients")
        for i, word in enumerate(words):
            self.pick(word, i)
        self.task = "park"
        self.move((0.127, 0.126, 0.063, 0.43), 1.3)
        self.task = "rest"
        self.move(self.last, 1.0)
        return self.result(words)

    def result(self, words):
        # Independent of the intended note. Score against only what was decoded.
        positions = self.positions()
        pairs = {
            frozenset((self.m.geom(c.geom1).name, self.m.geom(c.geom2).name))
            for c in self.d.contact
            if c.dist <= 0
        }
        placed = sorted(
            (k for k, p in positions.items() if np.linalg.norm(p[:2] - GOAL) < 0.012),
            key=lambda k: positions[k][2],
        )
        layers = []
        for i, k in enumerate(words):
            p = positions[k]
            linear_speed = float(np.linalg.norm(self.d.joint(k).qvel[:3]))
            metrics = {
                "name": k,
                "lift_with_both_jaws_mm": round(1000 * self.max_lift[k], 3),
                "carry_both_jaws": self.both_steps[k],
                "carry_steps": self.carry_steps[k],
                "center_error_mm": round(1000 * float(np.linalg.norm(p[:2] - GOAL)), 3),
                "height_error_mm": round(1000 * abs(float(p[2] - (i + 0.5) * H)), 3),
                "supported": frozenset((k, words[i - 1] if i else "floor")) in pairs,
                "speed_mm_s": round(linear_speed * 1000, 4),
            }
            metrics["pass"] = (
                self.max_lift[k] > 0.04
                and self.both_steps[k] == self.carry_steps[k] > 0
                and metrics["center_error_mm"] < 4
                and metrics["height_error_mm"] < 2
                and metrics["supported"]
                and linear_speed < 0.001
            )
            layers.append(metrics)
        (spare,) = set(BINS) - set(words)
        unused = float(np.linalg.norm(positions[spare] - [*BINS[spare], H / 2]))
        return {
            "observed_bottom_up": placed,
            "layers": layers,
            "unused": spare,
            "unused_displacement_mm": round(1000 * unused, 3),
            "pass": placed == words
            and unused < 0.001
            and all(row["pass"] for row in layers),
        }
