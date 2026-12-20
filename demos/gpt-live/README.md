# Arm Studio · SO-101

## Pan sweep with one teal cup

Start from the prepared hackathon root. The pan studio launches its own private MuJoCo controllers. Keep the OpenAI key in the workspace root .env as described below.

    hackathon/.venv/bin/python -B experiments/demos/gpt-live/server.py --sweep

Open http://127.0.0.1:18893/. The arm starts at rest with two free capsules in the fixed purple cap between its base and the teal cup. **Run drop** does one local pickup and sweep. **Reset to rest** centers the cup and refills the cap. Stop the process before starting the separate transfer scene on the same port.

### Reset & train with a fixed camera

**Reset & train** starts a fresh pair with the cup center randomly placed 18–40 mm outside the dotted arc, from −22° to +22° around its midpoint. It uses a centered reference if one has already been recorded at this control rate. A verified hit ends training immediately. After a miss GPT chooses both the reach at A and the jaw opening waypoint. The calibrated right camera fits the known rim circle in the first sweep frame. Only its estimated angle and radial offset, the commanded reach, sampled images and joint readings go to the reviewer. Reach is absolute, 0–50 mm beyond the original grip radius. The lift, elbow and wrist preset this reach during carry, holding grip height and pitch. Only pan and jaw opening change on the sweep. The target stays fixed until reset. The arm returns from B to pick up the other pill while the first stays where it landed. After two misses the simulator clears the spent pills and refills the cap at rest before the next pickup. The cup stays in place throughout the challenge.

Pickup uses calibrated joint targets at 200 Hz in the local MuJoCo plant, with 1 ms physics steps. It checks both pad contacts, lift height and stable grasp at A. At the controller handoff the measured grasp is aligned to the lower pan stop within 0.002 radians. The A-to-B sweep runs through native RUA at the selected rate. Only the sweep is pan-only. **Recordings** shows the pickup and sweep. The GPT timing review receives only samples from the sweep.

The right-side virtual webcam approximates the black clamp stand. Its lens is about 52 cm above the table, looking down 45° with a 61° vertical field of view. Every 30 ms the replay records a frame and the same tick’s pan angle, pan speed, jaw angle and jaw target. **Recordings** lets you replay recent drops at 1×, scrub by frame, or step through time samples with the joint readings. The clip viewer keeps up to six clips in memory. Restarting the server clears them.

On a missed drop, the server submits chronological JPEG samples from the displayed camera with matched readings to GPT. It includes up to five attempts (including the centered reference when available), with more frames around jaw motion. No simulator coordinates, privileged object poses, trajectory trail, contact flags or overhead image enter this review. GPT selects reach and timing and predicts its effect. A changed practice waypoint includes a second pan-only tracking point 25 percentage points farther along the same continuous sweep. The controller may retime the path. Pan limits, the other arm targets, tracking checks, gravity and contact physics stay the same.

MuJoCo independently checks the result. Practice stops on the first verified hit, after six attempts on the moved target, on a controller stop, or if GPT or the evidence is unavailable. A command to train sends simulation images and signals to OpenAI and incurs API usage. No physical webcam or robot is accessed.

## Original transfer scene

Use text or voice to ask a simulated arm to pick up a pill from a purple cap and drop it into a cup. The UI shows joint feedback, both-jaw contact, and an overhead view of the result.

Use the [Hebbian workspace](https://github.com/leonardltk/hebbian-workspace) with its sibling rua, hackathon and experiments checkouts. Follow the workspace native build instructions, then prepare the client from the workspace root.

    (cd hackathon && ../.local/tools/bin/uv sync --locked)

Run from the hackathon root on the prepared Mac. The native build and hackathon virtual environment must already exist. Keep OPENAI_API_KEY in the root .env. Start the dedicated simulator in one terminal.

    ./simulate.sh --port 18892 --tabletop

After READY, start the chat server in another terminal.

    hackathon/.venv/bin/python -B experiments/demos/gpt-live/server.py

Open http://127.0.0.1:18893/ on this Mac. The server checks the workspace launcher and simulator profile before moving. All tabs share one conversation and one arm. Stop cancels the current turn and requests a hold. Check for confirmation. To shut down, stop motion first, then press Ctrl-C in the chat terminal and the simulator terminal. Restart both after a simulator restart.

The Responses API receives chat and measured tool results. Ordinary chat does not send camera frames. Training sends sampled simulation frames. The server keeps ten completed exchanges in memory for follow-ups. GPT receives measured joint angles, object positions, pill location and the last eight completed actions. It can combine up to 12 steps per plan. The server checks the proposal before execution and each step against fresh state. A failed step stops the remaining sequence. Motion turns time out after 300 seconds. Available actions include wave, nod, center, relative joint changes up to 35 degrees, gripper opening and observation. The planner can refuse motions. Grip feedback can overshoot the nominal range at the mechanical limits.

Run offline checks with

    hackathon/.venv/bin/python -B experiments/demos/gpt-live/test_live.py
    hackathon/.venv/bin/python -B experiments/demos/gpt-live/test_intent.py
    hackathon/.venv/bin/python -B experiments/demos/gpt-live/test_transfer.py

For a live check, send “Wave hello” and watch the pan and roll readings alternate before returning to center. Send “Do that again faster, then open your gripper.” Check both action reports and the live grip reading. Send “Wave very slowly” and press Stop during motion. Confirm cancellation and stationary readings.

## Hands-free conversation

Click **Start voice**, allow microphone access and wait for **Listening**. Try “Wave slowly”, then ask “What are you doing?” or say “Stop the arm”. Use the on-screen Stop button for immediate cancellation without waiting for speech recognition. End voice releases the microphone and ends the Realtime session. Headphones help prevent echo. If the embedded browser blocks microphone access, open the same localhost URL in Chrome.

The local WebSocket on 127.0.0.1 port 18894 accepts one voice client from the UI origin. The server uses the simulator checkout’s websockets dependency and streams 24 kHz PCM audio to OpenAI gpt-realtime-2.1. Live voice incurs API usage while connected. The browser plays AI-generated speech. Voice and typed chat share simulator state and the displayed transcript but maintain separate conversation contexts. Restarting the server clears both. Voice actions use the same motion limits as text. There is no motion queue.

## Tabletop

The optional --tabletop flag adds a loose pill, purple cap and two empty cups. Click **Reset Scene** beside **Stop** while idle to return the arm home and restore the pill, cap and two empty cups. This keeps the visible chat log and clears prior text context and action history. Omit the flag for the original scene. The overview shows the objects, and the transfer tool receives object and contact measurements. Check settling and the open cup with

    rua/.venv/bin/python -B experiments/demos/gpt-live/test_tabletop.py

## Pill transfer

With --tabletop, say or type “Pick up the pill from the cap and drop it into the cup.” To reverse the transfer, try “Take it from the cup and put it back in the cap.” Ask “Where is it?” for the current measured location. Both voice and text map natural language to bounded simulator actions. An explicit destination takes priority. Recent actions help resolve references across turns. Requests can describe a desired result, combine gestures with placement, specify absolute or relative joint angles, pause, hover over a container or pick up and hold the pill across turns. A held pill can be placed or tossed before independent joint motion. The arm checks the pickup pose before reaching. It supports calibrated resting positions only. The transfer uses calibrated joint waypoints, gravity compensation on the arm, and narrow simulated gripper pads. The pill remains a free body throughout. Physics contacts and positions from the active fixture verify pickup, clearance and settling. The overhead view appears on confirmed cup contact. The arm has no general visual object recognition. A displaced pill, moved cup or interrupted transfer may require **Reset Scene**. Repeating the same explicit destination leaves the pill there. Cap verification uses the released position and height relative to the cap. Cup verification also requires contact with the cup.

## Cup 2 at 20 cm

The teal cup centre is at x = 55 mm and y = 200 mm, on the same line as the earlier 700 mm setup. Its rim radius is 36.77 mm and its height is 51 mm. Scaling horizontal dimensions by √0.5 halves the original opening area. The 20 cm coordinate stays fixed. The capsule and the teal cup are free bodies. No launch force is applied to the pill. The Cup 2 floor has a dedicated capsule contact with a 3 ms time constant to prevent fast impacts from penetrating the bottom. This pair does not participate in the grasp or flight.

### Full-range pan drop

Select **200 Hz** and **Run drop**. In the separate transfer scene select **1 axis · Pan A → B** first. The sweep starts with both jaws holding the capsule at the SO-101 lower pan stop. The goal is the upper stop. The exact RUA limits are −1.91986 and +1.91986 rad (displayed as −110° and +110°). The arm uses only base pan for travel. The other arm targets stay at lift −52.562°, elbow 6°, wrist bend 76.562° and roll −90°. The wrist camera stays above the hand.

The fixed simulator mount faces the existing cup when the encoder reads **0°**, halfway through the angular sweep. Its 85.48785° mounting yaw is applied around the shoulder axis once, before the stationary grasp. The pivot and the cup keep their table positions. Both RUA and MuJoCo use the same mount. The start check projects the closed gripper’s pad centre onto the table at 0° and requires an offset below 0.1 mm. The dotted guide shows this projected path. Its markers have no mass or collisions.

**Open at** sets the jaw waypoint as a percentage of commanded angular travel. RUA can retime the path when the waypoint changes. The capsule keeps moving sideways as it falls, so the jaws need to open before the midpoint. Changing the control rate selects a measured preset. An explicit percentage overrides it for that run.

| RUA rate | Waypoint | Jaw command | Pill free | Peak pan speed | Rim error |
| --- | --- | --- | --- | --- | --- |
| 50 Hz | 40% | 1,674 ms | 1,750 ms | 1.726 rad/s | 10.22 mm |
| 200 Hz | 41.2% | 1,649 ms | 1,732 ms | 1.682 rad/s | 5.45 mm |

These are simulator measurements. Timing starts when measured pan first exceeds 0.01 rad/s towards B. The opening command is the first increase over the held jaw target by more than 1 microradian. Separation is the first sample after final arm contact. Each run measures these events again. At 200 Hz the encoder settled at +109.914° for the upper-limit goal. At 50 Hz using 41.2% caused RUA to stop because it could not confirm the waypoint in time. The simulator preserves the stop and reports it.

The replay runs at 1×. The separate transfer studio uses a gold trajectory trace. Camera practice uses clean frames. A hit requires a clean downward release during the sweep, a downward crossing inside the rim, at least 200 ms settled in contact with the upright cup, and the pan stopped within 0.25° of B. A slip, arm recontact or obstruction before rim crossing invalidates the drop. **Stop** cancels the run. In the sweep studio **Reset to rest** restores two pills in the cap. Pan drops never enter the wrist-learning or Silver Lane export path.

### Other motions and limits

In the separate transfer scene, **2 axes · Wrist + pan** and **1 axis · Wrist** retain the earlier throws. Select either and click **Run throw**. Each trial loads a separate local RUA simulator, checks its identity and limits, confirms a stationary two-pad grasp and compiles a single continuous move with a gripper waypoint.

The controls offer 50, 100, 200, 500 and 1,000 Hz. Only the control frequency in a temporary simulator profile changes. All comparisons use 1 ms MuJoCo integration, the standard command delay, collision and surface guards, and RUA ceilings of 2.5 rad/s, 5 rad/s² and 80 rad/s³. The rate is expressed in simulation time. The native path planner can use a lower speed to satisfy timing, tracking and braking constraints. None of the frequency trials writes a hardware job.

Each trial measures horizontal travel from final arm separation to descending rim height and the residual horizontal error from the cup centre. For a wrist throw a clean hit requires a completed job, upward and forward free flight, no early slip or arm recontact, downward entry and at least 200 ms settled in contact with the upright cup. An invalid release can leave the pill inside the cup and still fail this check. Misses remain visible.

## GPT and natural language

Try “Move left to right and drop the pill into Cup 2” for the calibrated pan sweep, “Flick the pill into Cup 2 at 200 Hz using the wrist and pan” or “Try the wrist alone at 50 Hz.” The server validates the selected motion and rate. **Run drop** and **Run throw** both run locally without a GPT call.

**GPT wrist · 50 Hz** starts the separate wrist-only learning loop. GPT proposes a throw from the measured scene and reviews up to five recorded throws, using sampled video and time-aligned telemetry. The simulator can change the starting elbow tilt between attempts. It keeps the other targets fixed through the flick. Rejected proposals get at most three revisions. Unavailable GPT or missing evidence pauses the loop. Training stops at the first verified hit. Only this stock 50 Hz path can write local Silver Lane review files after independent replay. No code submits a job to hardware.

The smaller cup training record lives in `.local/arm-studio/cup2-20cm-small/`, separate from the 30 cm and 70 cm results. The former experimental faster wrist and its replay are disabled. A previous faster-wrist result does not establish stock RUA performance.

## Throws from the cap

Explicitly ask for pickup from the cap followed by a toss to use the live tabletop. It estimates release timing from the measured bearings, corrects missed throws, and allows up to three attempts, or five for a requested practice round. **Reset Scene** restores the tabletop and keeps the learned corrections in `.local/arm-studio/arm-only-20cm-small.jsonl`. The two nearby containers support controlled transfer. Cup 2 is a throw target.
