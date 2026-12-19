# Duet · 20 December 2026

**Run the two-arm simulator live.** Two SO-101s completed a butterfly in three turns. The strongest demo is changing only Coral’s choice of spot. Coral’s measured mark moved 10.88 mm inward and Blue’s moved 10.46 mm inward, even though Blue received no instruction about the change.

[Interactive replay and camera views](Duet.html) · [25.5 s MP4](artifacts/duet03/duet.mp4) · [Final page](artifacts/duet03/sheet.png) · [Spot comparison](artifacts/display-4.png)

- [x] Verified the pinned RUA bimanual simulator and fresh joint samples before motion.
- [x] Implemented two independent vision policies with distinct camera views.
- [x] Measured both pens, varied visual cues and tested missing cues.
- [x] Checked the live display and replay, parked and disabled both arms, and stopped the temporary services.

## Three-minute demo

| Time | Action |
|---|---|
| 0–20 s | Launch the command below and open the printed local display link. Introduce the rule that each artist gets one photo on its turn. |
| 20–100 s | Follow the live poses, ink and active camera inset. Point out that Coral independently chooses the spot. Watch Blue respond. |
| 100–150 s | In [Duet](Duet.html), click **Change the spot**. Compare both trials and the [measured centers](artifacts/spot-change.json). |
| 150–180 s | Show **2 · Coral replies** and **3 · Blue finishes**. Explain that one physical arm could take both turns. |

Keep the MP4 open as a fallback if the simulator stalls or either port is busy. The clip re-renders sampled joint positions and contact ink at 3× speed, omits the final disable wait and holds the result for three seconds. The camera insets use the actual decision frames. No private recording or API calls were made.

## Run locally on this Mac

```bash
cd demos/duet
PY="$(cd ../../.. && pwd)/rua/.venv/bin/python"
"$PY" -B experiments/duet.py --live
```

Open the new run’s `live.html` in a browser. The file reads a local JPEG and keeps the final image after shutdown. Each invocation creates a new timestamped folder under `artifacts/`. RUA uses loopback 19125 and its camera service uses 19225. The display uses no other server. The launcher refuses occupied ports, uses the cached model and native binaries, disables RUA session recording and limits the run to 210 seconds. Ctrl-C ends its child processes.

```bash
# Same opening, different spot. Run after the first simulator exits.
"$PY" -B experiments/duet.py --live --right inner
# Smaller opening wing in a different position
"$PY" -B experiments/duet.py --left compact --right inner

# Offline verification against the saved trials
"$PY" -B experiments/test_duet.py -v
"$PY" -B experiments/evidence.py artifacts/duet03
"$PY" -B experiments/compare_spots.py
"$PY" -B experiments/one_arm.py artifacts/duet03
# Rebuild a clip with ffmpeg and macOS OpenGL. Substitute a fresh run folder as needed.
"$PY" -B experiments/stage.py artifacts/duet03
```

## What each agent saw

| Turn | Only camera input to that artist | Decision | Measured result |
|---|---|---|---|
| Blue opens | [Left, blank](artifacts/duet03/00-left_page.jpg) | [Preset left outline](artifacts/duet03/01-left.json) | [305.7 mm wing](artifacts/duet03/01-sheet.png) |
| Coral replies | [Right, blue wing](artifacts/duet03/01-right_page.jpg) | [Trace 3,401 blue pixels, reflect 24 points and choose a spot](artifacts/duet03/02-right.json) | [288.4 mm wing and 55.5 mm spot](artifacts/duet03/02-sheet.png) |
| Blue finishes | [Left, coral wing and spot](artifacts/duet03/02-left_page.jpg) | [Find the separate ring and mirror its center and size](artifacts/duet03/03-left.json) | [Matching spot, body and feelers](artifacts/duet03/03-sheet.png) |

[Policies](experiments/policies.py) run as fresh, deterministic processes. Each gets its own role, private style setting and a single calibrated 640 × 480 JPEG on standard input. They share the butterfly convention and a page axis. Neither receives the other’s plan, trace, camera, positions, messages or an image of the contact plot. The [supervisor](experiments/conductor.py) schedules turns, checks parking, solves nib inverse kinematics and sends native joint jobs. The two fixed oblique page cameras are separate from the [left wrist](artifacts/duet03/00-left_wrist.jpg), [right wrist](artifacts/duet03/00-right_wrist.jpg) and [overview](artifacts/duet03/03-overview.jpg), which are diagnostic only.

**Scope.** These are task-specific computer vision agents. No LLM, learned policy or hardware was used. Native RUA at revision `45d359c4` drove two MuJoCo plants with counterbalanced arms and mounted compliant tips. The [fixture](experiments/duet_scene.py) samples actual nib–paper contact at plant-step boundaries. It paints persistent virtual ink only between consecutive contact samples. The 3D viewer reconstructs the motion from joint feedback. The flat plot is a measurement. A very brief lift or collision between samples could be missed.

## Evidence

| Trial | Wall time | Blue / coral sampled path | Mirrored wing / spot error, p95 |
|---|---:|---:|---:|
| [Compact, inner](artifacts/duet02/evidence.json) | 86.26 s | 441.4 / 295.9 mm | 2.14 / 1.36 mm |
| [Wide, outer, live display](artifacts/duet03/evidence.json) | 90.03 s | 492.9 / 343.9 mm | 2.09 / 1.26 mm |
| [Wide, inner, live display](artifacts/duet04/evidence.json) | 86.64 s | 492.8 / 343.9 mm | 2.09 / 1.87 mm |

Each trial had six contact intervals, three completed jobs and zero sampled arm contacts or simultaneous pens. Error measures the 95th percentile of nearest-sample distances in both directions after reflecting one path. Path length includes motion within contact, including retracing. [Raw trace](artifacts/duet03/trace.jsonl) · [Identity](artifacts/duet03/identity.json) · [Parked state](artifacts/duet03/parked.json)

[Ten offline tests passed](artifacts/test-results.txt). The right agent withheld its stroke on both blank and incomplete pages. Removing only the coral spot from detected ink made the left agent wait. Replaying the saved frames reproduced the decisions. In the two wide trials the opening decisions were byte-identical. [Desktop](artifacts/display-2.png), [mobile](artifacts/display-3.png) and [local display](artifacts/display-live.png) checks passed in headless Chromium. FFmpeg decoded all 383 MP4 frames.

## Issues and limits

- [Hard nib](artifacts/pen01/sheet.png) and [first soft tip](artifacts/pen02/sheet.png) left gaps. [Gentler acceleration and compliant contact](artifacts/pen03/sheet.png) fixed the probe. Later trials compensated for lateral tip deflection. Small hooks and asymmetry remain.
- Early startup hit sandbox loopback restrictions and a timestamp serialization error. Standard review allowed local simulation. The serializer was fixed. [The first full drawing](artifacts/duet01/evidence.json) succeeded, but unplugging the fixture before stopping the controller caused shutdown warnings. The final launcher parks, disables and shuts the controller down first.
- RUA reported one clearance-check budget miss on the compact run and two on [wide outer](artifacts/duet03/controller.log). [Wide inner](artifacts/duet04/controller.log) had no such warning. Both live displays finished with zero controller trips and zero loop overruns. These warnings mean some clearance checks were skipped. The logs abbreviate local paths.
- The policies rely on good lighting, color separation, calibration and a connected outline. The opening shape, order and visual vocabulary are programmed. This demonstrates visual coordination within a defined task.

## One event arm

Keep the agents separate and serialize their access through one operator-controlled arm. Park clear of the sheet and take a new calibrated overhead photo after each turn. A single pen would require segmenting new ink by comparing successive registered images. Retaining two colors would require an approved pen-change procedure and recalibration. Neither change has been tested.

An [offline centered-arm check](artifacts/duet03/one-arm.json) solved all 83 drawing and lift targets within joint limits, with 0.1406 rad minimum margin. It did not execute them, test intervening paths, check collisions or establish safe physical contact. Before any hardware attempt, confirm the assigned robot, operator and stop controls, secure the paper and pen mount, calibrate the camera, nib offset and contact height, then validate clearance, return path and a supervised test stroke. Use the simulation for the three-minute slot.
