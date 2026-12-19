# Recipe in motion

**Go for a three-minute simulator demo.** An SO-101 writes a three-line sushi order with the ink hidden. A separate decoder reads only noisy pen positions. A fresh arm simulation copies the handwriting, then another picks up three loose props and stacks them in the order it read.

[Watch the 49.5-second replay](artifacts/recipe.mp4) · [Live challenge example](artifacts/challenge/preview.jpg) · [Held-out handwriting](artifacts/holdout-reveal.jpg) · [Held-out stack](artifacts/holdout-final.jpg)

| Result | First note | Held-out note |
|---|---|---|
| Order from bottom to top | Rice → tuna → nori | Rice → nori → egg |
| Exact reconstruction | 12/12 letters, 3/3 words | 11/11 letters, 3/3 words |
| Original and copy contact intervals | 21 and 21 | 19 and 19 |
| Mean / 95th percentile ink error | 0.354 / 0.971 mm | 0.404 / 0.990 mm |
| Original ink within 1 mm of copy | 96.67% | 95.27% |
| Correctly placed layers | 3/3 | 3/3 |
| Largest horizontal placement error | 0.612 mm | 0.666 mm |
| Unused prop | Egg stayed in tray | Tuna stayed in tray |
| Evidence | [Results](artifacts/run1/demo/result.json) · [Copy](artifacts/run1/demo/copy.png) · [Stack trace](artifacts/run1/demo/stack.json) | [Results](artifacts/run1/holdout/result.json) · [Copy](artifacts/run1/holdout/copy.png) · [Stack trace](artifacts/run1/holdout/stack.json) |

The held-out order used a different layer sequence, ingredient, writing seed and sensor seed. The [worker hash and cases](cases.json) were frozen before the first held-out recognition attempt. Both cases use the same synthetic writer style and alphabet. The result demonstrates a new combination within that style. Generalization to a human writer is untested.

**[All 24 live choices passed](artifacts/live-checks.json).** The [live check](verify_live.py) runs separate writer and solver programs on every three-item permutation, with the same synthetic writing and noise seeds for each order. It checks for numeric-only input, correct decoded order, successful physical execution and final layer order. The two cases above additionally measure copy fidelity.

## How to present it

1. **First 25 seconds** — Ask the audience to guess what the arm is writing. Explain that a line means “place this ingredient next.” The sensor supplies calibrated 3D tip positions, including height above the page. The original ink stays hidden until the comparison.
2. **Next 50 seconds** — Play the [silent clip](artifacts/recipe.mp4). The first note is revealed at 12 seconds. The held-out example starts at 28.5 seconds. Point out that the unused prop changes.
3. **Next 65 seconds** — Let someone choose three distinct words from RICE, TUNA, NORI and EGG. Run the pipe below, replacing only the three words. Show the resulting preview. The writer process exits after emitting XYZ. The solver has no recipe argument. It measures the stack after letting go.
4. **Last 40 seconds** — Show the raw triples and replay the held-out motion file through the decoder. Explain why estimating the tip through an occlusion is the largest remaining hardware problem.

Use the clip as a fallback if the display cannot render MuJoCo. Both physics and recognition run offline without a graphics context. Only the optional poster and clip renderer need CoreGraphics.

## Run on this Mac

From a terminal, use the existing pinned interpreter. Choose a fresh output directory on every invocation. No server, network, API key, additional build or package install is needed.

```bash
cd demos/recipe
P="$(cd ../../.. && pwd)/rua/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
set -o pipefail
OUT="artifacts/live-$(date +%s)"
"$P" write_note.py RICE EGG TUNA | "$P" solve_note.py "$OUT" --poster
open "$OUT/preview.jpg"
```

Drop `--poster` on a headless machine and inspect `copy.png` and `execution.json` instead. The live program verifies the physical result against the decoded order. It deliberately has no original for scoring. Use the two-case evaluator for reconstruction scores.

```bash
# Replay just the isolated decoder on the held-out observations
head -c 160 artifacts/run1/holdout/motion.json
echo
"$P" isolate.py artifacts/run1/holdout/motion.json

# Regenerate both scored cases, then check the recorded evidence and failure controls
"$P" demo.py "artifacts/eval-$(date +%s)"
"$P" test_recipe.py

# Optional bounded sweeps and local video rebuild from run1
"$P" verify_live.py
"$P" stress.py
"$P" render.py --stills
"$P" render.py
```

## What the decoder can see

[Writer](write_note.py) → [XYZ only](artifacts/run1/holdout/motion.json) → [isolated process](isolate.py) → [glyph decoder](decoder.py) → [strokes and text](artifacts/run1/holdout/decoded.json) → [copy and assembly](solve_note.py).

- The [synthetic writer](author.py) drives a rigid pen. The [sensor](pen.py) samples its measured tip at 100 Hz, adds independent 0.12 mm Gaussian noise per coordinate and rounds to 0.1 mm. The first note sent 2,530 numeric triples. The second sent 2,338. The sensor exports no ink, timing labels, target commands, word IDs, pressure, joint states, seed or camera.
- The live writer and solver are separate programs. Inside the solver, Python starts the fixed worker with `-I -S -B`, an empty environment and working directory, closed extra descriptors and a six-second timeout. The worker imports only json, math and sys. After startup an audit hook rejects audited operations, including file opens. The worker has ten independently specified letter skeletons and no word list. It infers pen lifts from height, groups letters by spacing and scores normalized shapes. The copy follows the simplified measured paths, so the writer's slant and imperfections survive.
- The [first receipt](artifacts/run1/demo/receipt.json) and [held-out receipt](artifacts/run1/holdout/receipt.json) record SHA-256 hashes of the precise stdin, worker and raw stdout. Replaying the raw file reproduces the same output. The decoder knows neither which file was read nor the reference. This is verifiable evidence for the reviewed implementation. This test assumes trusted Python and worker code. The audit hook provides a check on that code, without OS-level confinement.
- **[Eight tests passed](artifacts/tests.txt)**. They check a denied file read, worker code and imports, replay hashes, changed decoy answers, swapped trajectories, shuffled samples, empty input, erased XY, lifted-only motion, injected labels, wrong simulator identity, unstocked orders, inverted stack order and interrupted grip evidence. The [test source](test_recipe.py) shows the checks.

## What moved and what was approximated

**Actual MuJoCo dynamics.** The [fixture](bench.py) checks the local simulator profile, driver, pinned SO-101 model and joint/actuator identities before motion. It uses the cached Hebbian soft-gripper-camera MJCF from the RUA checkout and MuJoCo 4.1.0. An inverse-kinematics controller drives position actuators at 400 Hz. Only the initial pose is set on the dynamic arm. The IK scratch state and film renderer use separate data. Contact with the sheet makes ink. In the [kitchen](kitchen.py), four 18 g free bodies interact with the gripper and gravity. No welds, attached targets or object teleports are used.

**Approximations.** This is direct local MuJoCo without the native RUA server, its command delay or safety controller. The arm is gravity compensated, the finger friction and solver are tuned, the stock positions are fixed, and the tool change is a scene reset. The tray decorations and plate are visual marks on the supporting floor. A calibrated simulated tip replaces vision. The replay suppresses original ink during writing. There is no physical screen in the simulator. These are rigid ingredient tokens and a stack instruction, with no cooking or deformable food. No live language model, hardware, human recordings or external services were used.

**Scoring.** [The evaluator](demo.py) checks exact text separately from physical copying. Copy distance averages the two directed nearest-point means over measured contact samples in millimetres. The 95th percentile pools both directions. Both directions must have at least 90% within 1 mm and the interval counts must match. Execution compares observed bottom-up order to decoded instructions. Each block must lift over 40 mm with both jaws, maintain two-jaw contact on all 440 transfer steps, finish within 4 mm horizontally and 2 mm vertically, touch its expected support and move below 1 mm/s after a one-second rest. The spare must finish within 1 mm of its initial nominal pose. Both end-to-end cases passed, including agreement with the original order.

## Robustness, failures and next hardware work

- [Noise sweep](artifacts/stress.json) covered all 24 ordered selections of three out of four ingredients with different writing seeds. The decoder got 24/24 exact at 0.12 mm and 24/24 at 0.30 mm per-axis noise. At 0.60 mm it rejected 21, got two exact and read EGG as EOG once. The inventory check blocks EOG. A separate execution sweep supplied the intended orders directly and passed 24/24, independent of sensor noise.
- The initial gripper approach pushed blocks aside. Moving the fixed jaw clear of the near edge corrected it. A stiff nib also bounced, splitting a 21-stroke test into 533 contact intervals. Compliant contact settings removed the fragmentation. Sandboxed offscreen rendering initially failed with an invalid CoreGraphics connection. Local rendering succeeded after standard approval review.
- Physical demonstration would need a calibrated tip tracker that stays visible above the occluder, a repeatable page plane, grip and tray calibration, pen compliance, an actual tool swap and supervised testing through the real controller. Start by measuring position error over pen lifts. The synthetic noise sweep does not establish a hardware tolerance.

**Verification note.** The saved [original](artifacts/run1/) and [rerun](artifacts/rerun/) directories compare byte for byte. The full MP4 decodes cleanly. Formatting and basic Ruff checks passed. The broader lint profile flags B023 on the frozen decoder’s local distance function. It is consumed synchronously within each loop iteration and never stored. I preserved the worker bytes so the pre-holdout hash remains reproducible.

## Milestones

- [x] Hidden synthetic note and numeric-only sensor
- [x] Worker isolation, negative controls and held-out recognition
- [x] Measured SO-101 copy and free-body stacking
- [x] Independent reconstruction and execution scores
- [x] [Byte-identical rerun](artifacts/rerun/) and local H.264 replay, 990 frames at 20 fps
- [x] Separate live writer and solver verified on 24/24 choices. All simulations ended. No servers or viewers were started.
