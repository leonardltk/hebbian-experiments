"""Isolated worker. Its only task input is an array of pen XYZ triples in mm."""

import json
import math
import sys

# Independently specified 5 x 7 glyph skeletons. No word list or recipe grammar.
GLYPHS = {
    "A": ["..#..", ".#.#.", ".#.#.", "#...#", "#####", "#...#", "#...#"],
    "C": [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "G": [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."],
    "I": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"],
    "N": ["#...#", "##..#", "##..#", "#.#.#", "#..##", "#..##", "#...#"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "R": ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "U": ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
}
TEMPLATES = {
    char: [
        (x, y) for y, row in enumerate(rows) for x, bit in enumerate(row) if bit == "#"
    ]
    for char, rows in GLYPHS.items()
}


def guard(event, args):
    # No imports, file I/O, networking, environment updates, or subprocesses.
    raise PermissionError(event)


def strokes_from_xyz(rows):
    if type(rows) is not list or not 8 <= len(rows) <= 8000:
        raise ValueError("missing or oversized motion")
    current = []
    strokes = []
    for p in rows:
        if (
            type(p) is not list
            or len(p) != 3
            or not all(
                type(n) in (int, float) and math.isfinite(n) and abs(n) <= 200
                for n in p
            )
        ):
            raise ValueError("expected finite XYZ only")
        x, y, z = p
        # 0 is the calibrated plane. Hysteresis avoids splitting noisy strokes.
        if z < (0.9 if current else 0.4):
            if current and math.dist((x, y), current[-1]) > 3.5:
                raise ValueError("discontinuous motion")
            current.append((x, y))
        elif current:
            if len(current) >= 6:
                strokes.append(current)
            current = []
    if current or not strokes or len(strokes) > 48:
        raise ValueError("incomplete or empty note")
    return strokes


def simplify(points):
    # Three-sample box filter followed by polyline simplification in mm.
    smooth = [
        tuple(round(sum(axis) / 3, 3) for axis in zip(*points[i - 1 : i + 2]))
        for i in range(1, len(points) - 1)
    ]
    todo = [(0, len(smooth) - 1)]
    keep = {0, len(smooth) - 1}
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        x, y = smooth[a]
        u, v = smooth[b][0] - x, smooth[b][1] - y

        def residual(i):
            dx, dy = smooth[i][0] - x, smooth[i][1] - y
            t = max(0, min(1, (dx * u + dy * v) / max(0.0001, u * u + v * v)))
            return math.hypot(dx - u * t, dy - v * t)

        err, index = max((residual(i), i) for i in range(a + 1, b))
        if err > 0.40:
            keep.add(index)
            todo.extend([(a, index), (index, b)])
    return [smooth[i] for i in sorted(keep)]


def nearest(points, template):
    return sum(
        min((x - u) ** 2 + (y - v) ** 2 for u, v in template) for x, y in points
    ) / len(points)


def read_letter(points):
    xs, ys = zip(*points)
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    if not 6 <= w <= 16 or not 10 <= h <= 19:
        raise ValueError("out-of-size glyph")
    x0, y0 = min(xs), min(ys)
    # Remove dwell bias by keeping just one point per quarter-cell.
    sample = sorted(
        {
            (round(16 * (x - x0) / w) / 4, round(24 * (y - y0) / h) / 4)
            for x, y in points
        }
    )
    scores = sorted(
        (nearest(sample, t) + nearest(t, sample), k) for k, t in TEMPLATES.items()
    )
    best, letter = scores[0]
    gap = scores[1][0] - best
    if best > 0.65 or gap < 0.03:
        raise ValueError("uncertain glyph")
    return {"char": letter, "distance": round(best, 4), "margin": round(gap, 4)}


def decode(rows):
    strokes = strokes_from_xyz(rows)
    # Group spatially separated block capitals, preserving the order of pen travel.
    lines = []
    for stroke in strokes:
        xs, ys = zip(*stroke)
        if not lines or min(ys) > lines[-1]["bottom"] + 4:
            lines.append({"bottom": max(ys), "cells": []})
        line = lines[-1]
        line["bottom"] = max(line["bottom"], max(ys))
        cells = line["cells"]
        if not cells or min(xs) > cells[-1]["right"] + 4:
            cells.append({"right": max(xs), "points": []})
        cells[-1]["right"] = max(cells[-1]["right"], max(xs))
        cells[-1]["points"].extend(stroke)
    glyphs = [[read_letter(c["points"]) for c in line["cells"]] for line in lines]
    return {
        "words": ["".join(c["char"] for c in line) for line in glyphs],
        "letters": glyphs,
        "strokes": [simplify(s) for s in strokes],
    }


if __name__ == "__main__":
    sys.addaudithook(guard)
    try:
        result = decode(json.loads(sys.stdin.buffer.read(500001)))
    except (ValueError, TypeError, PermissionError) as exc:
        result = {"error": str(exc)}
    print(json.dumps(result, separators=(",", ":")))
