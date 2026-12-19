"""Local presentation for archived and live runs. Uses measured samples only on the robot page."""

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from score import mm
from stereo import H, W, video

BG = "#0d1b29"
TEXT = "#f7f6ee"
DIM = "#afc6ce"
AQUA = "#71e1cb"
GOLD = "#ffc655"
BLUE = "#102759"
SIZE = (1280, 720)
PANEL = (584, 410)
LABELS = {
    "fish": "Sketch",
    "word": "Handwritten word",
    "plane": "Held-out sketch",
    "calibration": "Calibration",
}


@lru_cache
def font(size, face=5):
    name = "Avenir Next" if face >= 0 else "Menlo"
    return ImageFont.truetype(
        "/System/Library/Fonts/" + name + ".ttc", size, index=max(0, face)
    )


def text(draw, x, y, value, size=20, color=TEXT, face=5, anchor="lm"):
    draw.text((x, y), value, fill=color, font=font(size, face), anchor=anchor)


class Sheet:
    def __init__(self, ink):
        self.img = Image.new("RGB", tuple(v * 2 for v in PANEL), "#faf9f4")
        self.previous = None
        self.draw = ImageDraw.Draw(self.img)
        self.radius = 12 if ink else 7
        self.color = BLUE if ink else "#107568"
        self.distance = 0.0

    def mark(self, x, y, down):
        a, b = round(584 + x * 7.5), round(410 + y * 7.5)
        if down:
            r = self.radius
            if self.previous is not None:
                self.draw.line([self.previous, (a, b)], fill=self.color, width=2 * r)
            self.draw.ellipse((a - r, b - r, a + r, b + r), fill=self.color)
        self.previous = (a, b) if down else None

    def panel(self, point=None):
        img = self.img.resize(PANEL, Image.Resampling.LANCZOS)
        if point:
            x, y = point
            x = round(292 + x * 3.75)
            y = round(205 + y * 3.75)
            pen = ImageDraw.Draw(img)
            pen.ellipse((x - 10, y - 10, x + 10, y + 10), outline="#e63349", width=3)
            pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#e63349")
        return img


def view(
    case,
    left,
    right,
    *,
    heading,
    subheads,
    tag,
    info,
    footer,
    progress,
    badge,
    active=True,
):
    img = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(img)
    text(d, 44, 42, "INVISIBLE INK", 19, AQUA, 0)
    text(d, 222, 42, "/   " + LABELS[case], 19, DIM, 2)
    text(d, 1236, 42, tag, 18, DIM, -1, "rm")
    text(d, 42, 94, heading, 41, TEXT, 2)
    text(d, 44, 160, subheads[0], 22, TEXT, 2)
    text(d, 652, 160, subheads[1], 22, TEXT, 2)
    if left.size != PANEL:
        left = left.resize(PANEL, Image.Resampling.LANCZOS)
    img.paste(left, (44, 188))
    img.paste(right, (652, 188))
    d.rectangle((44, 610, 1235, 613), fill="#2a3c47")
    d.rectangle((44, 610, 44 + int(progress * 1191), 613), fill=AQUA)
    c = AQUA if active else GOLD
    d.rounded_rectangle((44, 641, 195, 683), radius=21, fill=c)
    text(d, 119, 663, badge, 17, BG, 0, "mm")
    text(d, 216, 663, info, 20, TEXT, 2)
    text(d, 1236, 663, footer, 19, DIM, 5, "rm")
    return img


def watch(case, movie, rec, skip=1, rate=30):
    paper = Sheet(False)
    total = len(rec["xyz"])
    for i, pair in enumerate(video(movie)):
        x, y, z = rec["xyz"][i]
        down = rec["down"][i]
        paper.mark(x, y, down)
        if i % skip and i != total - 1:
            continue
        left = pair.crop((35, 0, W - 35, H))
        yield view(
            case,
            left,
            paper.panel((x, y)),
            heading="Follow the pen on a blank page.",
            subheads=(
                "Synthetic stereo  /  left camera",
                "Recovered path from both cameras",
            ),
            tag=f"01   WATCH    {skip * rate / 30:g}×",
            badge="CONTACT" if down else "LIFTED",
            info=f"Estimated height   {max(0, z):.1f} mm",
            active=down,
            footer=f"Frame {i + 1} of {total}     /     No ink in either view",
            progress=(i + 1) / total,
        )


class RobotView:
    def __init__(self, case, scene):
        self.case = case
        self.scene = scene
        self.paper = Sheet(True)
        self.distance = 0
        self.last = None
        self.scene.cam.azimuth = 50
        self.scene.cam.elevation = -38
        self.scene.cam.distance = 0.31
        self.scene.cam.lookat[:] = [0.23, 0, 0.04]

    def frame(self, t, progress, tag):
        s = self.scene
        old = s.cursor
        row = s.advance(t)
        for sample in s.rows[old : s.cursor]:
            x, y = mm(sample)
            self.paper.mark(x, y, sample[2])
            if sample[2] and self.last is not None:
                a, b = self.last
                self.distance += ((x - a) ** 2 + (y - b) ** 2) ** 0.5
            self.last = (x, y) if sample[2] else None
        z = max(0, 1000 * row[1][2] - 14.5)
        down = row[2]
        left = s.render().crop((0, 15, 640, 465))
        return view(
            self.case,
            left,
            self.paper.panel(),
            heading="Draw only when the nib touches paper.",
            subheads=(
                "SO-101  /  measured joint positions",
                "Ink from simulated nib contact",
            ),
            tag=tag,
            info=f"Nib clearance   {z:.1f} mm",
            badge="CONTACT" if down else "LIFTED",
            active=down,
            footer=f"{row[0]:.1f} s     /     {self.distance:.0f} mm of ink travel",
            progress=progress,
        )


def compare(case, rec, result, folder):
    paper = Sheet(False)
    for (x, y, _), down in zip(rec["xyz"], rec["down"], strict=True):
        paper.mark(x, y, down)
    with Image.open(folder / "sheet.png") as image:
        ink = image.crop((228, 161, 852, 599)).resize(PANEL, Image.Resampling.LANCZOS)
    return view(
        case,
        paper.panel(),
        ink,
        heading="Compare the reconstruction with the ink.",
        subheads=("From the video", "From the SO-101 contact log"),
        tag="03   CHECK",
        badge="COMPLETE" if result["pass"] else "INSPECT",
        info=f"{result['groups']} strokes   /   {len(result['lifts'])} lifts",
        footer=f"{result['combined_mm']['rms']:.2f} mm RMS path error vs. original",
        progress=1,
    )
