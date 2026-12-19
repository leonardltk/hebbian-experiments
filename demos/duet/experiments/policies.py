"""Deterministic visual artists. One page JPEG in, one bounded drawing proposal out.
No RUA client, logs, path inputs, shared history or other agent's camera.
"""

import heapq
import json
import sys
from io import BytesIO

import numpy as np
from optics import SIZE, world_pixels
from PIL import Image


def read_ink(side, jpeg):
    with Image.open(BytesIO(jpeg)) as photo:
        if photo.size != SIZE:
            raise ValueError("Unexpected camera geometry")
        rgb = np.array(photo.convert("RGB"), dtype=np.int16)
    u, v = world_pixels(side)
    usable = (abs(u) < 105) & (abs(v) < 76)
    if np.mean(rgb[usable].min(axis=1) > 180) < 0.75:
        raise ValueError("No unobstructed white page")
    r, g, b = rgb.transpose(2, 0, 1)

    def pixels(mask):
        mask = mask & usable
        return np.column_stack((u[mask], v[mask]))

    return pixels((b > r + 70) & (b > g + 55)), pixels((r > b + 70) & (r > g + 60))


def island(points):
    """Find connected components on a 1 mm grid. Allow a 2 mm gap in the color mask."""
    pool = set(map(tuple, np.rint(points).astype(int).tolist()))
    if len(pool) > 4800:
        return []
    groups = []
    offsets = [
        (i, j) for i in range(-3, 4) for j in range(-3, 4) if 0 < i * i + j * j <= 9
    ]
    while pool:
        group = [min(pool)]
        pool.remove(group[0])
        for x, y in group:
            for dx, dy in offsets:
                near = x + dx, y + dy
                if near in pool:
                    pool.remove(near)
                    group.append(near)
        if len(group) > 15:
            groups.append(np.array(group))
    return sorted(groups, key=len, reverse=True)


def trace_wing(group):
    """Find an ink-supported path from the upper to lower root; resample by arc length."""
    cloud = set(map(tuple, group.tolist()))
    top = [(x, y) for x, y in cloud if abs(x) < 6 and y > 0]
    bottom = [(x, y) for x, y in cloud if abs(x) < 6 and y < -8]
    if not top or not bottom:
        return []
    start = min(top, key=lambda p: (abs(p[0]), p[1]))
    end = min(bottom, key=lambda p: (abs(p[0]), -p[1]))
    # Prefer the middle of the thick stroke. Penalise a skipped pixel heavily.
    neighbours = [
        (i, j) for i in range(-3, 4) for j in range(-3, 4) if 0 < i * i + j * j <= 9
    ]
    cost = {
        p: 1.0
        + 0.13
        * (len(neighbours) - sum((p[0] + i, p[1] + j) in cloud for i, j in neighbours))
        for p in cloud
    }
    heap = [(0, start)]
    best = {start: 0}
    parent = {}
    while heap:
        dist, p = heapq.heappop(heap)
        if dist > best[p]:
            continue
        if p == end:
            break
        for i, j in neighbours:
            nxt = p[0] + i, p[1] + j
            if nxt not in cloud:
                continue
            length = (i * i + j * j) ** 0.5
            score = dist + length * cost[nxt] + (10 if length > 1.5 else 0)
            if score < best.get(nxt, float("inf")):
                parent[nxt] = p
                best[nxt] = score
                heapq.heappush(heap, (score, nxt))
    if end not in parent:
        return []
    pts = [end]
    while pts[-1] != start:
        pts.append(parent[pts[-1]])
    pts = np.array(pts[::-1])
    arc = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
    if not 185 < arc[-1] < 370:
        return []
    ticks = np.linspace(0, arc[-1], int(arc[-1] / 13) + 1)
    smooth = np.array([pts[abs(arc - t) < 3].mean(axis=0) for t in ticks])
    smooth[[0, -1], 0] = 0
    return smooth


def ring(center, radius):
    t = np.linspace(0, 2 * np.pi, 9)
    return np.array(center) + radius * np.column_stack((np.cos(t), np.sin(t)))


def left_agent(blue, red, style):
    if not len(blue) and not len(red):
        # Personal opening gesture; its dimensions are never sent to the other artist.
        outline = np.array(
            [
                [0, 14],
                [-15, 28],
                [-30, 40],
                [-46, 49],
                [-63, 54],
                [-78, 51],
                [-85, 40],
                [-83, 25],
                [-74, 11],
                [-60, 1],
                [-40, -5],
                [-55, -13],
                [-64, -26],
                [-62, -41],
                [-50, -52],
                [-34, -54],
                [-21, -47],
                [-10, -34],
                [0, -18],
            ],
            float,
        )
        if style == "compact":
            outline *= np.array([0.84, 0.9])
            outline[:, 1] -= 9
        return "Start with a blue wing on the empty page", {}, [outline]
    groups = island(red)
    if len(groups) != 2 or len(island(blue)) != 1:
        return "Wait for the coral wing and its separate spot", {}, []
    wing, spot = groups
    span = np.ptp(spot, axis=0)
    root = wing[abs(wing[:, 0]) < 7]
    if len(root) < 5 or not (np.all((span >= 11) & (span <= 28)) and len(wing) > 400):
        return "Cannot localize the coral details", {}, []
    center = (spot.min(axis=0) + spot.max(axis=0)) / 2
    if not (23 < center[0] < 71 and -2 < center[1] < 43):
        return "Spot outside expected area", {}, []
    radius = float(np.clip(span.mean() / 2 - 2, 6, 11))
    head = float(root[:, 1].max() + 5)
    tail = float(root[:, 1].min() - 7)
    centerline = [[0, tail], [0, (head + tail) / 2], [0, head]]
    feelers = [
        [-22, head + 19],
        [-10, head + 16],
        [0, head],
        [10, head + 16],
        [22, head + 19],
    ]
    return (
        "Reflect the coral spot and finish the body and feelers",
        {"coral_spot_mm": center.tolist(), "radius_mm": radius},
        [ring([-center[0], center[1]], radius), centerline, feelers],
    )


def right_agent(blue, red, style):
    groups = island(blue)
    if len(red) or len(groups) != 1:
        return "Wait for one continuous blue wing", {}, []
    line = trace_wing(groups[0])
    if not len(line) or line[:, 0].min() > -60 or line[:, 0].max() > 6:
        return "No complete contour connecting the roots", {}, []
    line[:, 0] *= -1
    lo, hi = line.min(axis=0), line.max(axis=0)
    # Choose the position within the reflected wing independently.
    center = [
        hi[0] * (0.59 if style == "inner" else 0.72),
        lo[1] + 0.75 * (hi[1] - lo[1]),
    ]
    radius = hi[0] * 0.104
    return (
        "Reflect the observed blue contour and add a coral spot",
        {
            "arc_samples": len(line),
            "bounds_mm": [lo.tolist(), hi.tolist()],
            "spot_mm": center,
        },
        [line, ring(center, radius)],
    )


def decide(side, jpeg, style="default"):
    blue, red = read_ink(side, jpeg)
    intent, found, strokes = {"left": left_agent, "right": right_agent}[side](
        blue, red, style
    )
    return {
        "agent": side,
        "blue_pixels": len(blue),
        "coral_pixels": len(red),
        "intent": intent,
        "features": found,
        "strokes": [np.round(stroke, 2).tolist() for stroke in strokes],
    }


if __name__ == "__main__":
    print(
        json.dumps(decide(sys.argv[1], sys.stdin.buffer.read(1_000_000), sys.argv[2]))
    )
