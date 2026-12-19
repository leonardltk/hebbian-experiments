"""Counterfactual baseline using the same decoded stereo coordinates in both panels."""

import json
from pathlib import Path

import numpy as np

from score import length, read
from screen import Sheet, view


def compare_lifts(case):
    folder = Path("artifacts") / case
    rec = read(folder, "recovered")
    flat = Sheet(False)
    split = Sheet(False)
    extra = 0.0
    prev = None
    for (x, y, z), down in zip(rec["xyz"], rec["down"], strict=True):
        if prev is not None:
            a, b, was_down = prev
            if not (down and was_down):
                extra += np.hypot(x - a, y - b)
                flat.color = "#cf4355"
            else:
                flat.color = split.color
        flat.mark(x, y, True)
        split.mark(x, y, down)
        prev = x, y, down
    count = len(rec["strokes"])
    points = np.array(rec["xyz"])
    pressed = sum(length(np.array(p)) for p in rec["strokes"])
    assert abs(length(points[:, :2]) - pressed - extra) < 0.001
    result = {
        "planar_mm": round(length(points[:, :2]), 2),
        "inferred_contact_mm": round(pressed, 2),
        "air_travel_mm": round(float(extra), 2),
        "internal_lifts": count - 1,
    }
    (folder / "lifts.json").write_text(json.dumps(result, indent=2))
    view(
        case,
        flat.panel(),
        split.panel(),
        heading="What if the pen never lifted?",
        subheads=("All motion  /  extra marks in red", "Only inferred contact"),
        tag="STEREO   /   CONTROL",
        badge="VIDEO ONLY",
        info=f"{count - 1} lifts between strokes",
        footer=f"{extra:.1f} mm of travel excluded from the drawing",
        progress=1,
    ).save(folder / "lifts.png")
    print(case, result)


if __name__ == "__main__":
    for name in ["plane", "fish", "word"]:
        compare_lifts(name)
