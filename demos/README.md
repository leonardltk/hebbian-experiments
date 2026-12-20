# SO-101 experiments

**[Arm Studio · Pill transfer](gpt-live/README.md)** — Use speech or text to move a loose pill from a cap into a cup in MuJoCo. Requires a local simulator and OpenAI API access.

**Watch first.** Download [the combined video](All-six.mp4) for a three-minute overview. To choose, loop or slow down a demo, extract the complete ZIP and open [Replay.html](Replay.html) in Chrome. Keep the folders together. Playback works offline without Python, an API key or hardware.

| Start | Demo | What to watch |
| --- | --- | --- |
| 0:00 | [Hidden recipe](recipe/REPORT.md) | The arm reconstructs a hidden note from pen motion and stacks three ingredient tokens in order. |
| 0:50 | [Sushi mat](sushi/REPORT.md) | A planned grip folds the mat. A 6 mm offset misses the tab. |
| 1:10 | [Motion echo](dance/REPORT.md) | The arm follows a video marker with 34 ms mean timing error. |
| 1:22 | [Invisible ink](redraw/REPORT.md) | Stereo footage of a moving pen becomes a sketch or handwritten word. |
| 2:06 | [Salad service](kitchen/REPORT.md) | Generated speech selects ingredients. An ambiguous order leaves the arm still. |
| 2:35 | [Butterfly duet](duet/REPORT.md) | Two arms respond to each other's marks through separate cameras. |

## What was tested

These are recorded MuJoCo simulations with task-specific controllers. The recipe runs directly in MuJoCo. The other demos use the RUA simulator. The inputs are controlled and the duet uses deterministic vision policies. No physical arm, live Astra call or live microphone is needed for the replays. The reports describe limitations, negative examples and measurements. Historical logs have local paths redacted.

## Reproduce a run

For simulator development, use a Mac with the prepared [RUA checkout](https://github.com/Hebbian-Robotics/rua/tree/45d359c4540dd4cf2234f6a84bcf604a56111c4e) beside this repository. For example, use `workspace/rua` and `workspace/experiments/demos`. For a standalone ZIP, put the extracted `demos` directory under `experiments`. Start report commands from `experiments` and use fresh output directories. Existing artifacts are test evidence.

The tested setup used Python 3.14.5, uv, Rust, protoc, Xcode command-line tools and FFmpeg. In the pinned `rua` checkout, prepare the SDK and simulator assets with `uv run --locked rua-dev setup`, then run `cargo build --locked -p livekit-cameras -p hebbian-rua-server -p hebbian-rua`. Run the stock SO-101 simulator once to populate its model cache. Use the interpreter in `rua/.venv` for the demo commands. See the [simulator instructions](https://github.com/Hebbian-Robotics/rua/blob/45d359c4540dd4cf2234f6a84bcf604a56111c4e/docs/simulation.md) for details.

Run `bash demos/test.sh` from the repo root for the six offline suites. The demos include adapted RUA examples under [Apache 2.0](LICENSE-RUA).
