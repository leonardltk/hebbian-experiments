# SO-101 simulator practice

[Explore six robot demos](demos/README.md) · [Download the replay reel](demos/All-six.mp4)

The sibling `../rua` checkout provides the compiled server, media companion and MuJoCo fixture. Follow the [workspace build steps](https://github.com/leonardltk/hebbian-workspace) once. The standalone Python client here uses the matching published SDK.

## Start a practice session

From this directory run the following command. Remove `--verify` for a stationary start.

```bash
uv run --locked python simulator.py --verify
```

The launcher creates a fresh simulator-only controller, verifies its profile and waits for fresh joint readings. Verification runs Hebbian’s `hello_robot.py`, compares joint positions, checks the open gripper and decodes two camera images in `artifacts/`. The session stays on `http://127.0.0.1:8792` for clients. Press Ctrl-C in the launcher terminal to stop. Add `--once` for a single test and automatic shutdown.

## Inspect a running arm

From a second terminal in this directory, refresh the two views without requesting control.

```bash
uv run --locked python snapshot.py
open artifacts/latest/sim_overview.jpg artifacts/latest/sim_wrist.jpg
```

To run another instance, pass a free `--port` to both scripts. Set `RUA_API_URL` accordingly in the [team client](https://github.com/leonardltk/hebbian-hackathon). An occupied port must never be used to infer that a simulator is running. Confirm the launcher’s READY line and the selected profile before any agent test.

## Configuration notes

The pinned RUA revision requires `controllers/main.json` in a configuration directory. The launcher uses a temporary directory, the official single-arm profile, and a specific free loopback media port. Port zero can start the server but breaks camera forwarding. Camera files, recordings and local settings stay out of Git.
