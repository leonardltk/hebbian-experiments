# Salad service · 20 December 2026

**Go for a three-minute simulator demo with the supplied speech samples.** The SO-101 slides the requested salad slices onto a plate. An either/or order leaves the arm disabled and prompts for clarification. Use the typed fallback for audience suggestions.

[Watch the 29.6-second replay with sound](artifacts/salad.mp4) · [See a paddle contact](artifacts/contact.jpg) · [Read the test results](artifacts/checks.txt)

- [x] Generated four synthetic orders locally and decoded their audio with a seven-word vocabulary.
- [x] Connected the pinned RUA controller to a fresh MuJoCo plant and verified identity before motion.
- [x] Measured free prop positions, paddle contacts, plate support and movement of unrequested items.
- [x] Passed 13 offline tests and audited eight successful runs, including three display runs.
- [x] Rendered the replay and stopped the temporary services.

## Run on this Mac

Run one order at a time. Each starts a fresh scene and saves evidence in a new folder under `artifacts/`. No install or API key required on this Mac.

```bash
cd demos/kitchen
bash demo.sh garden
bash demo.sh sunset
bash demo.sh choice
bash demo.sh text "salad with cucumber and carrot without tomato"
```

The [launcher](demo.sh) plays the WAV with `afplay` before enable and shows the arm in FFplay. Add `--headless` to save a silent MP4. **Check the visible window and speakers before presenting.** Both main orders ran headlessly. FFplay passed a typed clarification test with dummy drivers. Keep the clip ready as backup.

| Stage time | What to show |
|---|---|
| 0–30 s | Explain the three props and the teal paddle. Identify the speech as generated, then run `garden`. |
| 30–75 s | Point out the tomato and cucumber moving while carrot stays at zero. Run `sunset` to show an explicit exclusion. |
| 75–115 s | Run `choice`. Show the clarification question and all three displacement readings at zero. |
| 115–180 s | Take a typed selection from the audience. Show the final plate and explain the fixed layout. Keep the clip available if setup takes longer. |

Type any distinct selection of tomato, cucumber and carrot joined by “and” or commas. You can append “without” and one unselected ingredient. Alternatives, duplicates, conflicts, unknown ingredients and incomplete requests prompt clarification. Submit the clarified order as a new run.

## Evidence

All five primary cases matched their expected selections. Distances are net horizontal displacements in millimetres, rounded to one decimal. Times are simulated seconds including the initial and final observations.

| Input and linked result | Tomato | Cucumber | Carrot | Time | Outcome |
|---|---:|---:|---:|---:|---|
| [Tomato and cucumber please](artifacts/garden/result.json) · [WAV](samples/orders/garden.wav) | 126.3 | 166.2 | 0.0 | 13.64 | [Two plated](artifacts/garden/receipt.jpg) |
| [Carrot without tomato](artifacts/sunset/result.json) · [WAV](samples/orders/sunset.wav) | 0.0 | 0.0 | 204.9 | 7.94 | [Only carrot](artifacts/sunset/receipt.jpg) |
| [Cucumber or carrot](artifacts/choice/result.json) · [WAV](samples/orders/choice.wav) | 0.0 | 0.0 | 0.0 | 1.20 | [Disabled, no jobs](artifacts/choice/events.jsonl) |
| [Cucumber and carrot without tomato](artifacts/fallback/result.json) · typed | 0.0 | 164.9 | 204.9 | 14.30 | [Two plated](artifacts/fallback/sim_overview.jpg) |
| [Carrot and tomato and cucumber](artifacts/trio/result.json) · [WAV](samples/orders/trio.wav) | 126.6 | 165.1 | 204.9 | 20.34 | [Three plated](artifacts/trio/sim_overview.jpg) |

The [garden repeat](artifacts/live-20261220-004049-475257/result.json) measured 126.9 and 166.3 mm. The [sunset repeat](artifacts/live-20261220-004217-377155/result.json) measured 205.1 mm. The [typed ambiguity repeat](artifacts/live-20261220-004153-961389/receipt.jpg) stayed disabled. All eight audited controller logs showed zero overruns, no trip and a clean shutdown. Development failures are listed separately below.

**Pass criteria.** The [scorer](plate.py) requires paddle contact, ≥90 mm of displacement, the entire 16 mm radius slice inside the 84 mm radius plate, and plate support in ≥8 of the final 10 samples. All props must settle to <1 mm drift. Unrequested props must stay below 2 mm peak displacement with zero paddle contact. Unexpected contacts, a paddle strike on the surface, a wrong job sequence or arm motion during clarification fail the run. The [audit](verify.py) checks expected answers, WAV decoding, free joints, both cameras and controller logs.

For example, garden recorded 66 tomato and 78 cucumber paddle-contact samples. Both slices touched the plate in all ten ending samples. Carrot had no contact or measurable horizontal displacement. Inspect the [recognizer scores](artifacts/garden/order.json), [RUA jobs](artifacts/garden/events.jsonl), [50 Hz trace](artifacts/garden/trace.jsonl), [controller log](artifacts/garden/rua.log), [overview](artifacts/garden/sim_overview.jpg) and [wrist camera](artifacts/garden/sim_wrist.jpg). Brief contacts between samples can be missed.

## What is real and what is simplified

- **Motion.** Native RUA jobs drive the pinned SO-101 [MuJoCo plant](fixture.py). A mounted paddle on a gravity-compensated arm pushes three free 22 g bodies by contact. Gravity acts on the props. Nothing welds them to the tool or sets their path. The plate is only 0.35 mm high.
- **Planning.** The [recipe](recipe.py) selects fixed approach, lower, sweep, lift and park poses. This assumes rigid slices at known locations. There is no visual tracking, grasping, adaptation or cooking.
- **Speech.** [macOS Samantha](make_speech.py) generated reference words at 165 wpm and order words at 182 wpm with 220 ms gaps. The [decoder](orders.py) matches the audio spectrum of each separated word against seven templates. It recognizes the three ingredients plus “and”, “or”, “without” and “please”. Natural speech, room noise and other speakers are untested. No microphone, model API, personal recordings or cloud services were used.
- **Preview.** The [display](counter.py) reconstructs measured joint and prop poses. The replay uses 1.6× motion with normal-speed audio and held frames. FFmpeg decoded all 592 H.264 frames and the AAC track. Raw JPEGs come from the simulated cameras.
- **Isolation.** Loopback 19124 serves the API and 19224 serves the cameras. The launcher refuses busy ports and requires a fresh simulator manifest, updated feedback, `so101-mujoco` identity, one healthy arm named `arm` and its home pose. The run timeout is 85 seconds.

## Recheck and reproduce

```bash
cd demos/kitchen
bash demo.sh check
PY="$(cd ../../.. && pwd)/rua/.venv/bin/python"
"$PY" -B plate.py --wav samples/orders/choice.wav --decode-only
"$PY" -B plate.py --wav samples/orders/garden.wav
"$PY" -B plate.py --text "carrot without tomato"
"$PY" -B counter.py --clip
```

`check` runs [offline tests](test_kitchen.py) and audits all eight saved cases. Negative tests alter copies of traces to simulate missing contact, a prop moving and returning, missing support and an arm moving during clarification. For fresh runs use `"$PY" -B verify.py garden=RUN_FOLDER_NAME` with the printed garden folder name. Keep the local RUA checkout, cached model, native binaries and short socket paths intact.

## Failures and limits

- The sandbox returned a silent WAV from `say`, [blocked loopback binding](artifacts/dev01/events.jsonl) and denied the offscreen graphics context. Local automatic approval review allowed the required operations. The WAV files are already included.
- [Startup attempt](artifacts/dev02/events.jsonl) confused a profile with a generated robot alias. The client now selects the sole robot on the freshly launched server and verifies its profile explicitly.
- After the [first carrot sweep](artifacts/dev03/events.jsonl), the guard halted the next command. A bounded wait now allows fresh holding feedback to arrive. An inward paddle angle improved rim clearance. The [early three-slice pass](artifacts/dev04/result.json) predates clean shutdown handling and is excluded from the audit.
- [First typed run](artifacts/typed/events.jsonl) completed motion and disabled the arm, then the launcher hit a cleanup race. The current launcher lets the controller and fixture exit in order. The [typed rerun](artifacts/fallback/rua.log) shut down cleanly.
- **Hardware remains untested.** A physical trial would need a suitable paddle mount, measured tool and surface clearances, calibration without simulated gravity compensation, contact and stop validation, and testing with inert props. Real food handling would require separate hygiene and safety work. Keep this demo in simulation.
