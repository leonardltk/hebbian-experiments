"""Independent 24 fps test clip for the external-file path."""

from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw

from video import encode

GREEN = "54ed77"


def path(t):
    angle = 2 * pi * t / 8
    a = angle + 0.18 * sin(angle)
    return round(384 + 233 * cos(a)), round(216 - 145 * sin(2 * a + 0.55))


def ribbon(destination):
    base = Image.new("RGB", (768, 432), "#211733")
    grid = ImageDraw.Draw(base)
    for x in range(0, 768, 48):
        grid.line((x, 0, x, 432), fill="#392853")
    for y in range(0, 432, 48):
        grid.line((0, y, 768, y), fill="#392853")
    grid.line([path(i / 120) for i in range(961)], fill="#53356e", width=3)
    with encode(destination, base.size, fps=24) as write:
        for i in range(192):
            image = base.copy()
            draw = ImageDraw.Draw(image, "RGBA")
            t = i / 24
            for j in range(30, 0, -1):
                x, y = path(t - j / 40)
                r = (31 - j) * 0.35
                draw.ellipse(
                    (x - r, y - r, x + r, y + r), fill=(201, 88, 245, 180 - 5 * j)
                )
            x, y = path(t)
            draw.rounded_rectangle(
                (x - 19, y - 19, x + 19, y + 19),
                radius=9,
                fill="#" + GREEN,
                outline="#d7ffe0",
                width=3,
            )
            write(image)


if __name__ == "__main__":
    ribbon(Path(__file__).resolve().parent / "artifacts" / "ribbon.mp4")
