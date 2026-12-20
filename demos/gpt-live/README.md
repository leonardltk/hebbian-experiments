# Arm Studio · SO-101 pill transfer

Use text or voice to ask a simulated arm to pick up a pill from a purple cap and drop it into a cup. The UI shows joint feedback, both-jaw contact, and an overhead view of the result.

Use the [Hebbian workspace](https://github.com/leonardltk/hebbian-workspace) with its sibling rua, hackathon and experiments checkouts. Follow the workspace native build instructions, then prepare the client from the workspace root.

    (cd hackathon && ../.local/tools/bin/uv sync --locked)

Run from the hackathon root on the prepared Mac. The native build and hackathon virtual environment must already exist. Keep OPENAI_API_KEY in the root .env. Start the dedicated simulator in one terminal.

    ./simulate.sh --port 18892 --tabletop

After READY, start the chat server in another terminal.

    hackathon/.venv/bin/python -B experiments/demos/gpt-live/server.py

Open http://127.0.0.1:18893/ on this Mac. The server checks the workspace launcher and simulator profile before moving. All tabs share one conversation and one arm. Stop cancels the current turn and requests a hold. Check for confirmation. To shut down, stop motion first, then press Ctrl-C in the chat terminal and the simulator terminal. Restart both after a simulator restart.

The Responses API receives chat and measured tool results. Camera frames stay local. The server keeps ten completed exchanges in memory for follow-ups. Each turn allows six calls within 150 seconds. Available actions include wave, nod, center, relative joint changes up to 35 degrees, gripper opening and observation. The planner can refuse motions. Grip feedback can overshoot the nominal range at the mechanical limits.

Run offline checks with

    hackathon/.venv/bin/python -B experiments/demos/gpt-live/test_live.py
    hackathon/.venv/bin/python -B experiments/demos/gpt-live/test_transfer.py

For a live check, send “Wave hello” and watch the pan and roll readings alternate before returning to center. Send “Do that again faster, then open your gripper.” Check both action reports and the live grip reading. Send “Wave very slowly” and press Stop during motion. Confirm cancellation and stationary readings.

## Hands-free conversation

Click **Start voice**, allow microphone access and wait for **Listening**. Try “Wave slowly”, then ask “What are you doing?” or say “Stop the arm”. Use the on-screen Stop button for immediate cancellation without waiting for speech recognition. End voice releases the microphone and ends the Realtime session. Headphones help prevent echo. If the embedded browser blocks microphone access, open the same localhost URL in Chrome.

The local WebSocket on 127.0.0.1 port 18894 accepts one voice client from the UI origin. The server uses the simulator checkout’s websockets dependency and streams 24 kHz PCM audio to OpenAI gpt-realtime-2.1. Live voice incurs API usage while connected. The browser plays AI-generated speech. Voice and typed chat share simulator state and the displayed transcript but maintain separate conversation contexts. Restarting the server clears both. Voice actions use the same motion limits as text. There is no motion queue.

## Tabletop

The optional --tabletop flag adds a loose pill, purple cap and empty cup. Restart the simulator and chat server to reset the objects. Omit the flag for the original scene. The overview shows the objects, and the transfer tool receives object and contact measurements. Check settling and the open cup with

    rua/.venv/bin/python -B experiments/demos/gpt-live/test_tabletop.py

## Pill transfer

With --tabletop, say or type “Pick up the pill from the cap and drop it into the cup.” The transfer_pill action uses calibrated joint waypoints, gravity compensation on the arm, and narrow simulated gripper pads. The pill remains a free body throughout. Physics contacts and positions from the active fixture verify pickup, clearance and settling. The overhead view appears on confirmed cup contact. The arm has no general visual object recognition. A displaced pill, moved cup or interrupted transfer may require restarting both processes with the tabletop flag. A repeat request after success leaves the pill in the cup.
