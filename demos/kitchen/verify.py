"""Audit real saved runs against independent expected transcripts and orders."""

import itertools
import json
import math
import sys
from pathlib import Path

from PIL import Image

from orders import MENU, ROOT, listen, parse
from plate import assess
from recipe import HOME

# Expected order, plate occupancy, forbidden selections. These never drive the arm.
CASES = {
    "garden": ("tomato and cucumber please", ("tomato", "cucumber"), ()),
    "sunset": ("carrot without tomato", ("carrot",), ("tomato",)),
    "choice": ("cucumber or carrot", (), ()),
    "typed-hold": ("cucumber or carrot", (), ()),
    "fallback": (
        "salad with cucumber and carrot without tomato",
        ("cucumber", "carrot"),
        ("tomato",),
    ),
    "trio": ("carrot and tomato and cucumber", ("carrot", "tomato", "cucumber"), ()),
}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def verify(stem, run):
    text, want, forbidden = CASES[stem]
    out = ROOT / "artifacts" / run
    order = json.loads((out / "order.json").read_text())
    trace = [json.loads(s) for s in (out / "trace.jsonl").read_text().splitlines()]
    events = [json.loads(s) for s in (out / "events.jsonl").read_text().splitlines()]
    report = json.loads((out / "result.json").read_text())
    if stem not in ("fallback", "typed-hold"):
        ticket, scores = listen(ROOT / "samples/orders" / (stem + ".wav"))
        require(
            order["source"] == "wav" and order["matches"] == scores,
            "WAV evidence changed",
        )
    else:
        ticket = parse(text)
        require(order["source"] == "text", "Expected typed input")
    require(text == ticket.transcript == order["transcript"], "Transcript mismatch")
    require(want == ticket.items == tuple(order["items"]), "Wrong ingredients")
    require(forbidden == ticket.excluded == tuple(order["excluded"]), "Wrong exclusion")
    require(bool(ticket.clarify) == (not want), "Clarification mismatch")
    require(
        events[0]["event"] == "verified"
        and events[0]["robot"] == "so101-mujoco"
        and events[0]["mode"] == "disabled",
        "Unverified start",
    )
    require(
        events[-1]["event"] == "done" and events[-1]["mode"] == "disabled", "Unsafe end"
    )
    require(
        len(trace) > 20
        and all(0 < b["t"] - a["t"] < 0.05 for a, b in itertools.pairwise(trace)),
        "Nonmonotone or incomplete trace",
    )
    require(
        all(len(r["q"]) == 27 and all(math.isfinite(v) for v in r["q"]) for r in trace),
        "Invalid state",
    )
    # Three 7-DOF free poses followed by 5 arm joints and one jaw angle.
    for i, k in enumerate(MENU):
        require(
            all(row["q"][7 * i : 7 * i + 3] == row["xyz"][k] for row in trace),
            "Position does not match free joint",
        )
    jobs = [
        e["item"]
        for e in events
        if e["event"] == "result" and e["phase"]["state"] == "completed"
    ]
    require(tuple(jobs) == want, "Missing or wrong RUA completion")
    require(set(want) == set(trace[-1]["supported"]), "Wrong plate support set")
    require(
        set(want) == {k for row in trace for k in row["hits"]}, "Wrong paddle contacts"
    )
    arm_excursion = max(math.dist(row["q"][21:26], HOME) for row in trace)
    if not want:
        require(
            [e["event"] for e in events] == ["verified", "clarify", "done"],
            "Unsafe ambiguity",
        )
        require(arm_excursion < 1e-4, "Arm moved during clarification")
    else:
        require(arm_excursion > 1.0, "No arm motion")
    measured = assess(ticket, out)
    require(
        measured["ok"] and json.loads(json.dumps(measured)) == report,
        "Saved report does not match the trace",
    )
    for name in ("sim_overview", "sim_wrist"):
        with Image.open(out / (name + ".jpg")) as frame:
            frame.load()
            lo, hi = frame.convert("L").getextrema()
            require(frame.size == (640, 480) and hi > lo, "Invalid camera frame")
    log = (out / "rua.log").read_text()
    require(
        "Controller shut down cleanly" in log
        and '"tripped":null' in log
        and '"overruns":0' in log,
        "Inspect RUA controller log",
    )
    print(
        f"PASS  {run:34} {len(trace):4} samples   {len(jobs)} jobs   "
        + "   ".join(
            f"{k} {p['delta_mm']:.1f} mm" for k, p in measured["props"].items()
        )
    )


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["garden", "sunset", "choice", "fallback", "trio"]:
        case, _, name = arg.partition("=")
        if case not in CASES or (name and Path(name).name != name):
            raise ValueError("Use a case name or case=run-name.")
        verify(case, name or case)
