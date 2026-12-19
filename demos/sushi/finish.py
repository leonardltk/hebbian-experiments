"""Cosmetic, noncolliding geometry to show the mat slats, nori and dough layers."""


def decorate(xml, world, spine, flap, rice, pull, add, center, half):
    def paint(parent, kind, pos, size, color, **kwargs):
        add(
            parent,
            "geom",
            type=kind,
            pos=pos,
            size=size,
            rgba=(*color, 1),
            mass=0,
            contype=0,
            conaffinity=0,
            **kwargs,
        )

    def rect(parent, pos, size, color):
        paint(parent, "box", pos, size, color)

    dark = (0.036, 0.11, 0.093)
    ivory = (1, 0.93, 0.74)
    teak = (0.63, 0.34, 0.14)
    for body, start, width, z, count in [
        (world, 0.258, 0.068, 0.032, 11),
        (spine, -0.0397, 0.0394, 0, 7),
        (flap, -0.0377, 0.0374, 0, 6),
    ]:
        for i in range(count):
            x = start + (i + 0.5) * width / count
            tint = [(0.96, 0.68, 0.34), (0.92, 0.60, 0.26), (0.96, 0.74, 0.44)][i % 3]
            rect(body, (x, 0, z), (width / count * 0.46, 0.0561, 0.00313), tint)
            for side in [-1, 1]:
                rect(
                    body,
                    (x, side * 0.0562, z),
                    (width / count * 0.45, 0.0003, 0.0027),
                    tint,
                )
        for s in [-1, 1]:
            rect(
                body,
                (start + width / 2, s * 0.046, z),
                (width / 2, 0.00075, 0.00324),
                teak,
            )
        rect(
            body, (start + width / 2, 0, z + 0.00327), (width / 2, 0.053, 0.00026), dark
        )
        for side in [-1, 1]:
            rect(
                body,
                (start + width / 2, side * 0.052, z + 0.0036),
                (width / 2, 0.0006, 0.00012),
                (0.11, 0.28, 0.17),
            )
    for cap in [-1, 1]:
        # Colored inlays are one rigid free body with the white outer cylinder.
        for x, z, w, h, col in [
            (-0.004, 0.001, 0.006, 0.007, (1, 0.21, 0.08)),
            (0.006, 0.005, 0.0035, 0.005, (0.32, 0.66, 0.09)),
            (0.005, -0.005, 0.004, 0.004, (1, 0.64, 0.03)),
            (-0.005, 0.002, 0.005, 0.00065, (1, 0.59, 0.38)),
        ]:
            rect(
                rice,
                (x, cap * (0.06125 + (0.0003 if h < 0.001 else 0)), z),
                (w, 0.0005, h),
                col,
            )
        paint(
            pull,
            "cylinder",
            (0, cap * 0.0141, 0),
            (0.0045, 0.00018),
            ivory,
            quat="1 1 0 0",
        )
        paint(
            pull,
            "cylinder",
            (0, cap * 0.0144, 0),
            (0.002, 0.0002),
            dark,
            quat="1 1 0 0",
        )
    for i in range(10):
        rect(
            world,
            (center, 0.078 - i * 0.01735, 0.0145),
            (half + 0.0002, 0.00855, 0.01452),
            [(0.66, 0.37, 0.18), (0.7, 0.41, 0.19), (0.74, 0.45, 0.23)][i % 3],
        )
    # Matte dark worktop keeps the colored markers legible.
    mat = xml.find("asset/material")
    mat.set("reflectance", "0")
    floor = xml.find("asset/texture[@name='floor']")
    floor.set("rgb1", ".077 .129 .143")
    floor.set("rgb2", ".075 .125 .14")
    floor.set("markrgb", ".116 .174 .193")
    xml.find("worldbody/light").set("dir", ".4 .2 -1")
