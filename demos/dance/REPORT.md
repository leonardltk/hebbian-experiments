# Motion echo · morning report

**Ready for a three-minute simulator demo.** [Open the offline viewer](review.html) to switch runs and pause at a crossing. The [12-second MP4](artifacts/show/preview.mp4) works by itself. Both show the decoded clip beside the simulated SO-101 and its measured gripper path. The full run took 27.81 seconds here, including rendering.

The arm followed a single moving marker. On the comet clip, compensation reduced mean absolute timing error by **78%** across the same nine passes. A second clip changed the path, colour, aspect ratio and frame rate.

| Saved run | Matched passes | Mean absolute timing error | Worst pass | Planar RMSE | Evidence |
|---|---:|---:|---:|---:|---|
| [Comet baseline](artifacts/reference/preview.mp4) | 9/9 | 154.6 ms | 237.5 ms | 21.8 mm | [Metrics](artifacts/reference/metrics.json) · [Controller](artifacts/reference/server.log) |
| [Comet with compensation](artifacts/show/preview.mp4) | 9/9 | **33.8 ms** | 72.8 ms | **11.1 mm** | [Metrics](artifacts/show/metrics.json) · [Controller](artifacts/show/server.log) |
| [Green ribbon](artifacts/alternate/preview.mp4) | 6/6 | 29.9 ms | 63.2 ms | 8.5 mm | [Metrics](artifacts/alternate/metrics.json) · [Controller](artifacts/alternate/server.log) |

All three finished with zero extra crossings, controller trips, overruns or dropped trace records. These are individual trials. An [earlier compensated repeat](artifacts/sync/metrics.json) measured 28.9 ms and 10.8 mm. Expect some variation with machine load.

## Three-minute plan

| Time | What to show |
|---|---|
| 0–30 s | Play **Comet**. Orange traces the target, teal traces the measured gripper. Point out the wrist roll as the arm sweeps sideways. |
| 30–75 s | Select **Comet baseline**, click the upward pass at 8.175 s and switch back to **Comet**. The baseline crosses about 238 ms late. The compensated arm crosses within one video frame. |
| 75–135 s | Run the green ribbon command below. While it runs, explain how pixels become five joint angles and why the arm needs advance notice. Play the new MP4 from the printed folder. |
| 135–180 s | Show the measured error and the limits. Use the saved **Green ribbon** tab if the fresh run stalls. |

Use the rehearsed clips. Fast cuts, prolonged pauses, competing colours and human pose estimation are outside the demonstrated scope. I would pitch this as timing-aware imitation from a video marker. It needs no model call, but it would be a weak choice if the judging criterion requires a live agent.

## Run on the prepared Mac

The [launcher](dance.sh) uses the existing pinned RUA environment and FFmpeg. Each run creates a fresh folder under `artifacts/`. Only the two assigned loopback ports are used, 19122 for RUA and 19222 for its simulator media service. The launcher refuses occupied ports, checks fresh simulated feedback, then handles startup and shutdown.

```bash
cd demos/dance

# Generate a new comet clip, run the simulator and make the side-by-side video
bash dance.sh

# Swap in the second local clip and its marker colour
bash dance.sh artifacts/ribbon.mp4 --color 54ed77

# Compare direct samples with the compensated routine
bash dance.sh artifacts/comet.mp4 --baseline
```

For a new file, replace `artifacts/ribbon.mp4` with a local path and supply the marker’s six-digit RGB colour. Choose a short, uncut 2–20 s clip under 150 MB, with one solid high-contrast marker about 15–60 pixels wide after fitting into 640 × 480. Aim for smooth sweeps over a few seconds. Keep the marker visible at both ends and in at least 95% of frames. Gaps of up to three frames are interpolated. MP4 and MOV are convenient. Source audio is ignored.

```bash
# Inspect the decoded track and planned poses without starting a server
bash dance.sh artifacts/ribbon.mp4 --color 54ed77 --plan-only

# Separate the simulator and the offline render if graphics are unavailable
run="take-$(date +%Y%m%d-%H%M%S)"
bash dance.sh artifacts/ribbon.mp4 --color 54ed77 --name "$run" --no-video
bash dance.sh artifacts/ribbon.mp4 --replay "$run"
```

The [viewer](review.html) links the three saved trials. Keep it beside `artifacts/`. New runs print their own MP4 path. Use `--silent` to omit the synthesized soundtrack from a generated comet replay.

## What the numbers mean

- [Video tracking](video.py) decodes the source using presentation timestamps at 30 Hz. The [comet](artifacts/show/comet.mp4) and [ribbon](artifacts/ribbon.mp4) are original synthetic inputs. The planner consumes detected pixel centroids. The ribbon’s 192 input frames at 24 fps yield 240 analysis frames.
- [Motion mapping](movement.py) maps the frame into a 288 × 216 mm vertical plane centered at 212 mm height. It fits roughly one pose per second, adjusts four joints with the model Jacobian and adds wrist roll. The compensated plan looks ahead 150 ms, blends sampled and fitted positions, adds 4 mm of height and schedules the final target 120 ms earlier. These choices were tuned on the comet. Depth and roll are inferred.
- [Execution](run_sim.py) uses the native RUA server and unmodified SO-101 MuJoCo plant with gravity and servo dynamics. The opening pose and slow return are separate jobs. The dance took 12.063 s from submission through completion. [Identity](artifacts/show/identity.json) · [Submitted poses](artifacts/show/poses.csv) · [Job receipt](artifacts/show/dance.json) · [Holding](artifacts/show/final.json) · [Disabled](artifacts/show/disabled.json)
- [Scoring](score.py) starts the clock immediately before job submission. It computes tool position from the [50 Hz measured joints](artifacts/show/measured.csv), checked against [RUA state](artifacts/show/feedback.jsonl). For each axis with at least 20 mm travel, a pass crosses the midpoint of the source range. Each source event pairs once with the nearest same-direction crossing within 750 ms. Times are interpolated, so differences below the 33 ms video frame or 20 ms controller period are estimates. RMSE compares the two coordinates at [every video timestamp](artifacts/show/comparison.csv) without shifting playback. The display covers the source duration.
- [Replay](preview.py) renders recorded simulated joints with studio lighting and a projected tool trail. The gripper angle is interpolated from lower-rate state feedback. The [music](music.py) was synthesized after the run and adds chimes at measured crossings. No hardware, personal footage, camera recording, API key, live model call or mock arm was used.

## Verification and failure history

- [x] [11 offline tests passed](artifacts/tests.log), including simulated identity rejection, timing with a known delay and gaps in the video. Maximum centroid error against the generated comet was 0.564 px.
- [x] [Reconciled all three movies](artifacts/verification.log) with source pixels, saved jobs and compressed controller traces. [Comet raw cycles](artifacts/show/cycles.jsonl.gz) include the opening and return. The dance window contained 605 samples. The two comet runs had identical tracked source data.
- [x] [Checked the viewer](artifacts/viewer-check.log) in isolated headless Chrome for all three clip durations, row counts, half speed, seeking and time preservation. [Screenshot](artifacts/viewer.png). The first headless checks hit a browser teardown timeout. The revised check exited cleanly. A wrong-file replay was rejected.
- [x] Stopped the temporary processes and confirmed both ports free by binding and releasing them. Ruff and shell syntax checks passed.

An early [opening move](artifacts/trials/second/opening.json) outpaced state updates. The launcher now waits for holding feedback. The [first full dance](artifacts/trials/third/dance.json) completed, then the default fast shutdown tripped the simulated wrist effort limit. A separate [0.75 rad/s return](artifacts/show/return.json) and explicit disable fixed that. A [teardown race](artifacts/trials/baseline/server.log) also led to waiting for plant exit. The table uses the clean rerun.

```bash
PY="$(cd ../../.. && pwd)/rua/.venv/bin/python"
"$PY" -B -m unittest -v test_dance
"$PY" -B verify.py
```

**Hardware remains untested.** A physical version needs an authorized operator and assigned arm, verified calibration and joint limits, a clear measured workspace, an emergency stop and low-speed checks of load, lag and return to rest. Keep this launcher simulator-only.
