# Invisible Ink · morning report

**Run the fish live.** A simulated SO-101 can redraw a pen gesture from a video in which the page stays blank. Show the [13-second handwritten word](artifacts/word/preview.mp4) next. Keep the [44-second three-case replay](artifacts/invisible-ink.mp4) ready as a fallback. This is a **simulator demo using synthetic stereo footage**. No human recording, real arm, model call or network service outside loopback was needed.

**Result** · The held-out airplane passed twice with all three lifts, 0.62 mm RMS ink error and three brief contact gaps per run. Allow about one minute for a live case. Both rehearsals ran offscreen, so check the projector window before presenting.

[See the storyboard](artifacts/storyboard.jpg) · [Watch the unmarked stereo input](artifacts/fish/blank.mp4) · [See why lifts matter](artifacts/fish/lifts.png) · [Inspect the actual simulator camera](artifacts/fish/arm/sim_overview.jpg)

![Measured SO-101 joint replay and accumulating simulated contact ink](artifacts/fish/tracing.jpg)

## Three-minute live demo

Use this Mac with the prepared RUA checkout, macOS graphics access, FFmpeg, FFprobe and FFplay on PATH. Run from this folder. The command uses the pinned Python environment without installing packages.

```bash
cd demos/redraw
PY="$(cd ../../.. && pwd)/rua/.venv/bin/python"
"$PY" -B -u live.py fish
```

- **0–20 s** · Launch the command. Ask the audience what the pen is drawing. The left image is one of two synthetic cameras. The right shows the path recovered from both. The full input is decoded before playback.
- **20–70 s** · Watch the arm lower its orange pen. Point out the lift to the eye and the two bubbles. The display follows the running plant's joint and contact log. It takes about 39 seconds to draw. The viewer shows the comparison for four seconds and saves it in a new timestamped folder under `artifacts/`.
- **70–115 s** · Show [the red connecting lines](artifacts/fish/lifts.png) that ignoring height would add. Then play the [word](artifacts/word/preview.mp4). The dot on the i is separate.
- **115–180 s** · Show [the held-out airplane](artifacts/plane/compare.png). Explain the limits below. Leave time for a question. If the display stalls, stop this command with Ctrl-C and play the full replay. Avoid attempting hardware during this pitch.

Use `live.py plane` or `live.py word` for a fresh alternate. The launcher checks both local ports, starts a new native RUA simulator at 127.0.0.1 port 19123 with camera media on 19223, and shuts down its children on exit. A conflict aborts the launch. It checks the simulator manifest and plant socket, profile, single arm, joint names and bounds, fresh samples, fault and interlock status before enabling. It requires a completed job and a fresh idle hold. It does not attach to another server.

## What passed

All three final jobs completed and returned to holding. The tracker made **zero contact-state mistakes across 1,191 frames**, including six deliberate single-frame marker occlusions. These are original synthetic pen paths. The plane was created after the final tracking and planning changes and passed on its first attempt. The fish and word helped debug earlier versions, so only the plane is a fresh holdout.

| Case | Tracking XY RMS | Strokes / lifts | Raw contacts | Ink RMS / p95 | Target within 1.6 mm | Job time |
|---|---:|---:|---:|---:|---:|---:|
| [Airplane](artifacts/plane/arm/sheet.png) · held out | [0.059 mm](artifacts/plane/vision.json) | 4 / 3 | 7 | [0.624 / 1.142 mm](artifacts/plane/arm/score.json) | 99.95% | [34.1 s](artifacts/plane/arm/result.json) |
| [Fish](artifacts/fish/arm/sheet.png) | [0.059 mm](artifacts/fish/vision.json) | 6 / 5 | 7 | [0.449 / 0.758 mm](artifacts/fish/arm/score.json) | 100% | [38.8 s](artifacts/fish/arm/result.json) |
| [Handwritten “ink”](artifacts/word/arm/sheet.png) | [0.061 mm](artifacts/word/vision.json) | 5 / 4 | 7 | [0.465 / 0.781 mm](artifacts/word/arm/score.json) | 100% | [35.3 s](artifacts/word/arm/result.json) |

**Contact was imperfect.** The [plane trace](artifacts/plane/arm/trace.jsonl) had three brief gaps, the longest 80 ms. The [fish](artifacts/fish/arm/trace.jsonl) had one 20 ms gap and the [word](artifacts/word/arm/trace.jsonl) had two. These were near-surface bounces. The 12 intended between-stroke flights all cleared the sheet by 13.43–14.00 mm at their peaks. Only gaps reaching 3 mm count as separate lifts. The error calculation and ink display never bridge noncontact samples. The 3.2 mm ink diameter visually masks some short gaps. Contact is sampled at plant replies, about every 20 ms during motion, so briefer events may be missed.

**Error method.** [Scoring](score.py) compares decoded XY and height with the generator's timestamps. For ink, it matches strokes in order, samples the original and each uninterrupted contact path at up to 0.25 mm spacing and pools nearest-point distances in both directions. There is no fitted translation, rotation, scale or time alignment. This measures geometry, not handwriting speed. Endpoint errors are scored separately and reached 1.72 mm or less. Simulator pass criteria require the expected stroke count, up at both ends, p95 at most 2 mm, maximum at most 4 mm, endpoints under 4 mm, at least 95% target coverage within the 1.6 mm ink radius, and a completed job in holding. Tracking requires correct stroke count and all contact labels, with XY RMS below 0.5 mm.

## What the demo actually does

1. [Footage](footage.py) draws a tilted pen and a red tracking bead on a fresh dotted background for every frame. Two calibrated 640 × 400 synthetic views form a 30 fps video. The original [gestures](examples.py) and reference coordinates are used for generation and grading. The [tracker](stereo.py) receives only the compressed movie. No handwriting, font or shape classifier is used.
2. Red pixel centroids provide disparity. Triangulation gives height above the calibrated page. Hysteresis changes contact at 1.3 and 2.4 mm. The tracker interpolates only a single missing frame between nearby points of the same clear state. Ambiguous gaps abort. The [no-lift control](lifts.py) adds [139.87 mm](artifacts/fish/lifts.json) of planar travel on the fish.
3. [Planning](planner.py) simplifies each path and solves the pinned marker geometry with a MuJoCo Jacobian. It uses a fixed pitch sum, a 1.4 mm compliant preload and 1.3 mm compensation for radial deflection. The [client](draw.py) submits ordinary joint jobs through RUA. The [local fixture](experiments/drawing_scene.py) has a counterbalanced arm, a rigidly mounted marker and compliant nib contact. Ink appears only from simulated nib–sheet collision. No pickup, scripted joint teleportation during execution or painted target is involved.
4. The [live viewer](live.py) and [movie](movie.py) render the recorded or incoming joint positions from a second angle. The side panel plots measured contacts. The clip is a **rerender of measured motion** at 5× and shows video input at 4×. The original end-of-job cameras are separate from the rerender. The native [plane camera](artifacts/plane/arm/sim_overview.jpg), [wrist view](artifacts/plane/arm/sim_wrist.jpg), [identity](artifacts/plane/arm/identity.json), [submitted targets](artifacts/plane/arm/plan.json) and [raw job status](artifacts/plane/arm/phase.json) are saved alongside the trace.

## Checks and reruns

- [x] Calibrated with two strokes, saved both local code snapshots (archive excluded) and recorded [initial](artifacts/frozen.sha256) and [revised](artifacts/revised.sha256) hashes. The manifests describe the corresponding folders inside the archive. Later import and style cleanup reproduced every decoded path and submitted plan.
- [x] Passed [12 offline tests](artifacts/tests.log). The isolation test copies just the movie and tracker to a fresh folder, decodes with Python isolated mode and checks identical output. Other tests reject unsafe gaps, ambiguous markers, invalid workspace targets and wrong or unhealthy arm states. Only guard tests use mock state objects.
- [x] Ran three native simulated jobs and scored measured ink. A second [fish rehearsal](artifacts/live-fish-20261220-004143/arm/score.json) passed at 0.449 mm RMS. [548 frames](artifacts/live-fish-20261220-004143/display.json) were rendered from 1,945 changed states in 39.4 seconds with the window disabled. See [the local run log](artifacts/live-fish-20261220-004143/run.log).
- [x] Repeated the [airplane](artifacts/live-plane-20261220-004317/arm/score.json) with the final code and FFplay’s dummy video driver. The display rendered [492 frames from 1,697 states](artifacts/live-plane-20261220-004317/display.json). Both rehearsal processes exited successfully.
- [x] Encoded the local 1,309-frame H.264 movie at 1280 × 720, 30 fps, verified full decode and inspected sampled frames.

Use the `cd` and `PY` lines above first. The following commands need no running server.

```bash
"$PY" -B -m unittest -v test_redraw
"$PY" -B score.py artifacts/plane artifacts/plane/arm
"$PY" -B experiments/review_drawing.py artifacts/{fish,plane,word}/arm
"$PY" -B lifts.py
"$PY" -B movie.py "artifacts/replay-$(date +%s).mp4" fish plane word
```

To regenerate the entire held-out case from scratch, including one fresh simulator job, use the following sequence.

```bash
D="artifacts/recheck-$(date +%s)"
"$PY" -B footage.py plane "$D" &&
"$PY" -B stereo.py "$D/blank.mp4" "$D/recovered.json" &&
"$PY" -B draw.py "$D/recovered.json" "$D/arm" &&
"$PY" -B score.py "$D" "$D/arm"
```

The test environment used RUA `45d359c4540dd4cf2234f6a84bcf604a56111c4e`, Python 3.14.5, MuJoCo 4.1.0, NumPy 2.5.5, Pillow 13.0.0 and FFmpeg 8.1.1. Paths in the local fixture assume the prepared Mac checkout and cached robot assets. No OpenAI key, API call or API spending was needed.

## Failures and limits

- Compression artifacts initially confused the red filter. Tightening colour thresholds fixed [calibration](artifacts/calibration/vision.json). The sandbox also denied loopback binding and offscreen graphics. Standard automatic review allowed the scoped runs.
- A timestamp serialization error stopped the first preflight before enabling. Rapid startup also hit a port reuse delay. The second trial drew [37 contact intervals for two strokes](artifacts/trial02/score.json) and read the final state too early. Waiting for idle feedback, slowing touchdown, adjusting radial compensation and changing mounted nib contact time constant from 10 to 26 ms yielded [two unbroken intervals](artifacts/trial03/score.json) at 0.315 mm RMS.
- The [first fish attempt](artifacts/fish/stopped/failure.json) stopped at the tail's two sharp reversals. The new planner settles at sharp corners without lifting. A 10.59 mm displacement around a missing airborne frame stopped the first word decode. The new 14 mm allowance applies only when both neighbours are at least 5 mm above paper. Drawing gaps still have a strict 7 mm bound. The revised tracker reproduced the [same fish path](artifacts/fish/second.json).
- The native server can log a disconnected plant or broken pipe at teardown after the job, holding check and camera saves. Those messages are separate from a failed motion. The [stopped fish](artifacts/fish/stopped/trace.jsonl) is excluded from the results.
- **Hardware remains untested.** A real demo needs a visible tip marker, synchronized calibrated cameras or a depth camera, mapping to the physical page, and a measured marker offset. Validate hand occlusion, glare and slow near-page hovering. The synthetic 3–10 mm height transitions and known calibration make lift detection much easier. A real SO-101 also needs a compliant mount, contact-force testing, reachable workspace and safe operator checks. Do not transfer these simulator offsets or commands directly to hardware.
