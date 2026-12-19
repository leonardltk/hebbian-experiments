"""Two independently calibrated views of a 270 x 190 mm sheet.
Page coordinates in mm: right = -world Y, up = world X.
"""

import numpy as np

SIDES = ("left", "right")
CENTER = np.array([0.23, 0.0, 0.012])
FOV = 42.0
SIZE = (640, 480)
PALETTE = {"left": "#154cc9", "right": "#e23844"}


def basis(side):
    angle = np.deg2rad({"left": 19, "right": -19}[side])
    s, c = np.sin(angle), np.cos(angle)
    return np.array([[0, -c, s], [1, 0, 0], [0, s, c]])


def world_pixels(side):
    """Ray/plane intersection for every pixel. The input JPEG is never unprojected via simulator state."""
    w, h = SIZE
    y, x = np.indices((h, w))
    f = h / (2 * np.tan(np.deg2rad(FOV / 2)))
    right, up, back = basis(side)
    ray = (
        ((x + 0.5 - w / 2) / f)[..., None] * right
        + ((h / 2 - y - 0.5) / f)[..., None] * up
        - back
    )
    offset = 0.325 * back
    plane = (offset + ray * (-offset[2] / ray[..., 2:])) * 1000
    return -plane[..., 1], plane[..., 0]


def page(pos):
    return [-1000 * float(pos[1]), 1000 * (float(pos[0]) - 0.23)]


def world(u, v, z):
    return np.array([0.23 + v * 0.001, -u * 0.001, z])
