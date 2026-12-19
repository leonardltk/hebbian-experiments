# One SO-101 rolls and folds a sushi mat

**Ready for a live simulator demo.** I would lead with the [21-second side-by-side comparison](artifacts/comparison.mp4). The aligned gripper lifts a red tab and folds the mat around a striped filling. Shift the grip by 6 mm and the arm finishes the same 22 jobs with the mat still flat.

[Full success replay](artifacts/maki1/replay.mp4) · [Full failure replay](artifacts/miss/replay.mp4) · [Prop dimensions and test criteria](SETUP.md)

![Two runs at 13.8 seconds. The aligned arm holds the tab above the filling. The offset arm has lost it.](artifacts/comparison.jpg)

## What worked

The final fixture passed **3 of 3 aligned native RUA runs**. The closed fingers first rolled a free cylinder 28.1 mm toward the crease, turning it 94.7°. The arm then pinched the tab, swept it across the cylinder and let go. After release the lid and base remained in contact with the filling. Its net displacement was about 26.7 mm toward the arm and net turn about 90°.

| Native run | Both jaws held | Peak lift while held | Tab travel along X | Final bend | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| [Aligned 1](artifacts/maki1/summary.json) | 8.10 s | 97.96 mm | 160.16 mm | 180.48° | Pass |
| [Aligned 2](artifacts/maki2/summary.json) | 8.02 s | 97.95 mm | 160.17 mm | 180.48° | Pass |
| [Aligned 3](artifacts/maki3/summary.json) | 8.00 s | 97.95 mm | 160.19 mm | 180.48° | Pass |
| [6 mm miss](artifacts/miss/summary.json) | 0 s | 0 mm | 0 mm | −0.10° | Expected failure |

**Scope.** One actual RUA simulator controller drove the cached SO-101 model in MuJoCo. The trajectory is hand-designed, with numerical inverse kinematics and no vision adaptation. The two panels and rotating tab move passively from contact. The play-dough substitute is an already formed rigid cylinder. The green sheet is decorative. Bend is the sum of two hinge angles. This demonstrates a U-fold around three sides, leaving the fourth open. It does not simulate soft dough, a sealed roll or a wrap that stays on after mat removal. No hardware, live model calls, mocked motion or external publishing were used.

## Run on this Mac

The original prepared RUA checkout, asset cache and virtual environment are read-only dependencies. No key, package installation or pre-existing server is needed.

```bash
cd demos/sushi
PY="$(cd ../../.. && pwd)/rua/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1

# Start with the free tab, then run offline physics and verify saved native runs.
"$PY" probe.py
"$PY" -m unittest -v test_sushi
"$PY" trials.py
"$PY" verify.py maki1 maki2 maki3
"$PY" verify.py --expect-failure miss

# Fresh live run with a local viewer. Use a different run name each time.
"$PY" native.py demo1 --view
```

The last command takes roughly 30 seconds. It starts its own loopback RUA API on 19121 and media endpoint on 19221. It checks the simulator, single arm, fresh joints, initial pose, faults and interlocks before motion. It disables RUA session recording and closes its own processes. A separate ffplay viewer follows the local trace file. I tested its frame stream with an invisible SDL display and visually checked the rendered replays. The on-screen window was not tested. Omit `--view` for a terminal-only run.

```bash
# Same fixture, deliberate miss. Exit 1 with "Fold failed" is expected.
"$PY" native.py demo2 --miss --view
"$PY" verify.py --expect-failure demo2

# Optional local rendering, with CoreGraphics and FFmpeg.
"$PY" movie.py demo1
"$PY" movie.py demo1 --stills
"$PY" compare.py
```

The individual film goes to `artifacts/demo1/replay.mp4`. The comparison uses the saved `maki1` and `miss` traces at matching simulation times, skipping one repositioning interval. Both videos and the live viewer render measured poses. The controller never receives the overlay or the measurements as motion instructions.

## Three-minute demo

| Time | What to show |
| --- | --- |
| 0–30 s | Play the [comparison](artifacts/comparison.mp4). Ask the audience to watch the two jaw indicators as the fingers close. |
| 30–75 s | Run `native.py demo1 --view`. Point out the colored filling rotating, the tab lifting and the mat staying closed after release. Keep the [successful replay](artifacts/maki1/replay.mp4) ready if the display fails. |
| 75–120 s | Compare [the grasp](artifacts/maki1/grasp.jpg) with [the miss](artifacts/miss/grasp.jpg). The fixed jaw touched the red tab in the failed run. The moving jaw hit the lid. All 22 jobs still finished. |
| 120–180 s | Show [the end view](artifacts/maki1/end.jpg) and two measured outcomes, 28 mm of rolling travel and 180° of mat bend. Explain the rigid approximation and show the [fixture notes](SETUP.md). |

**Hardware recommendation.** Keep this demo in simulation. It depends on precise alignment and a raised, anchored fixture. For a future prototype, use a clamped riser, taped hinges, a high-friction pivoting tab, a striped foam dummy and a calibrated single arm. Test real contact, grip force, positioning and material behavior before attempting play-dough. These joint targets are simulator-only.

## Evidence and limits

- [First physics test](artifacts/probe-final.txt). The loose roller escaped at a 9 mm offset. With 10 mm offset and 10 mm depth it lifted 43.67 mm during 2.142 s of sampled two-jaw contact. The hinged setup uses a 9.5 mm offset.
- [Eight offline tests passed](artifacts/tests.txt), including the simulator guard, passive props, failed grips, late contact, missing samples and a blocked hinge. [Four native runs rechecked](artifacts/verify.txt). The verifier compares the planned targets with job results and recomputes the outcome from the trace.
- [Placement sweep](artifacts/sweep.txt) · [full results](artifacts/sweep.json). Eight of 14 deliberately varied offline cases passed. All four filling shifts of ±2 and ±4 mm passed. A +1 mm grip error produced a folded mat with late jaw engagement, which failed the grip test. At −2 mm it stayed flat. A flush hinge jammed. This is a sensitivity test with faster servo interpolation, not a reliability estimate. Run `"$PY" trials.py --sweep` to regenerate it.
- [First run commands](artifacts/maki1/commands.jsonl) · [physics samples](artifacts/maki1/trace.jsonl) · [end state](artifacts/maki1/final.json) · [miss samples](artifacts/miss/trace.jsonl). Samples are 20 ms apart. Briefer contact interruptions could be missed. The final 0.8 s showed only 0.002 mm tab drift in each aligned run and at least 68 mm from the hand reference to the tab center.
- Earlier failures informed the fixture. A [blocked hinge](artifacts/blocked.txt) needed a 4 mm gap. [An earlier return pose](artifacts/roll02/summary.json) brought the hand too close during shutdown. Raising the start pose cleared it. [An earlier miss](artifacts/slip.log) exposed a shutdown race after the controller exited. The launcher now waits for the socket plant. The final [aligned log](artifacts/maki3.log) and [negative control log](artifacts/miss.log) show clean shutdown, zero controller overruns and no trip.

## Milestones

- [x] Check the pinned single-arm simulator and assets.
- [x] Test contact and lift on a loose prop.
- [x] Roll a free filling and fold the passive mat.
- [x] Verify native RUA motion, release and the negative control.
- [x] Save replays, prop notes, commands and a demo recommendation.
