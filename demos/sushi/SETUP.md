# Fixture and measurement notes

The scene starts with an already shaped, striped play-dough log. The arm nudges it toward the crease, grasps the tab and folds the mat into a U around the log. The starting log, fixed board and pinned edge are essential setup. Everything is measured in the simulated base frame, with +X forward, +Y left and +Z up.

## Props

| Part | Model dimensions and placement in mm | Physical prototype idea |
| --- | --- | --- |
| Raised board | 160 × 174 × 29. Near edge X = 174, far edge X = 334, centered on Y = 0 | Clamp a rigid cutting board on a riser with room below the pull tab. |
| Mat base | 68 × 112 × 6, from X = 258 to 326. Top Z = 35 | Anchor the far section. A loose mat would slide with the pull. |
| Side and top panels | Both 112 wide and 6 thick, about 40 and 38 long. Hinge axes run along Y. First axis X = 254, Z = 32.1. The second is 40 closer to the arm at rest. Hinge stops at 94° and 106° | Try two scored, tape-backed bamboo panels with a 4 mm gap between the first hinge and fixed base. The [flush version jammed](artifacts/blocked.txt). |
| Pull | Red roller, Ø20 × 28, 12 g. Center X = 154, Y = 0, Z ≈ 32. A 22 × 8 × 4 neck bridges the gap to the lid. A passive axle allows the tab to rotate as the mat turns. | Use a light pivoting tab with high-friction end faces. Its center overhangs the board by 20 mm for finger clearance. Check for binding at the strap. |
| Filling | Free cylinder Ø34 × 122, 65 g, centered at (304, 0, 52.2), long axis parallel to Y | Start with a rigid foam dummy with colored stripes on the end to see rotation. Then compare a similarly sized play-dough cylinder. |

The white core and colored inlays move as one rigid body. The green nori, bamboo ribs, food colors and tab end marks are noncolliding decoration. The mat has two moving rigid panels, an anchored base and a roller joint. There is no independent sheet to peel away, dough deformation, adhesion, seam sealing or 360° closure. The model does not make a finished loose sushi roll.

## Motion and reproducibility

- [kitchen.py](kitchen.py) checks the cached SO-101 simulator profile and the URDF. The cached RUA checkout is `45d359c4540dd4cf2234f6a84bcf604a56111c4e`, asset pin `cebc667f5c8df182d08f248ce0760b8e4e2e71a0`. The tested Mac uses arm64 Python 3.14.5, MuJoCo 4.1.0, NumPy 2.5.5 and FFmpeg 8.1.1. The scripts use the prepared checkout paths directly.
- As in the drawing experiment, the arm is gravity compensated. Gravity still acts on the props. The contact model uses a 2 ms implicitfast step, elliptic friction, impedance ratio 100, 40 solver iterations and 4 no-slip iterations. The synthetic roller sliding friction is 1.7. The cylinder uses 0.82 with torsion and rolling friction. These are modeling choices. Material and force calibration remain open.
- A bounded numerical inverse kinematics solver plans joint targets in a separate MuJoCo state. It checks joint limits. The fixed jaw requires a 9.5 mm approach offset at 10 mm depth. Eleven points approximate a two-link arc. These angles determine arm targets only. The solver never commands the mat, strap, roller or filling. No equality constraints, welds or object pose resets drive the fold.
- [plant.py](plant.py) initializes the arm once and connects the native RUA controller using its simulator socket. It retains the profile grip cap of 10% and a 40 ms bus delay. [native.py](native.py) runs 22 jobs using joint limits of 0.55 rad/s for moves and 0.45 rad/s for the gripper. It checks the fresh, fault-free single simulator identity before enable and rechecks before each job. The controller and viewer run in separate processes. The high start pose also leaves room on the return during shutdown.
- [trials.py](trials.py) skips the native controller, timing and bus delay. It uses smooth interpolated servo commands for fast physics experiments. Differences in timing can produce different failures at the same offset. This is open-loop planning with measured outcomes. There is no vision feedback or automatic retry. [movie.py](movie.py) renders logged poses in a second model. Camera cuts and captions are for presentation only.
- The RUA plant adapter is based on the upstream simulation example under the [Apache 2.0 license](LICENSE-RUA). Original model assets remain in the prepared checkout.

## How to audit

Each native run has a configuration, planned path, job results, final controller state, physics trace and score. In `trace.jsonl`, time is seconds. Tab, hand and filling positions are in mm. `deg` contains the two hinge angles. The 16 values of `q` are the two hinges, the roller axle, the filling position in metres, its quaternion in wxyz order, the five arm angles and the jaw angle. The Y rotation estimate uses the quaternion's Y and W components for this nearly axis-aligned roll. `jaw_N` sums the simulated normal forces per jaw on the tab. These are solver outputs, not measurements of a physical motor.

[measure.py](measure.py) samples every 20 ms. Contacts and Cartesian positions describe the most recent force solve, up to one 2 ms step before the integrated joint pose. Faster interruptions could go undetected. The following acceptance criteria were chosen for this demonstration.

1. Start within 3° of flat. A jaw must touch the cylinder before grip, with over 20 mm travel toward the arm and over 65° of negative Y rotation before first bilateral contact. No further jaw pushes on the cylinder after grip.
2. The longest continuous interval of positive normal load on both tab faces must begin within 15° of flat and less than 15 mm above the starting height. It must last over a second, reach at least 60 mm lift and reach a bend of at least 150°. The tab must finish at least 130 mm farther along +X.
3. For the final 0.8 seconds, the side hinge must be between 75° and 105°, the sum between 160° and 200°, with the filling under the lid and touching both the lid and base. Its center must remain within the footprint. Hinge sum measures fold angle, not circumferential coverage.
4. The jaws must be off the tab in that window. The hand reference point must be over 50 mm from the tab center, with under 2 mm tab drift. This is a center distance, not a nearest-surface clearance. Other arm contacts with the scene fail the test.

[verify.py](verify.py) checks the native jobs against the saved path, the final holding state, and recomputes the same result from the trace. The console reports successful job completion independently of the physics verdict. A job can finish while the arm is empty.

## Before any physical attempt

A physical prototype still needs a mounted SO-101 with matching fingers, a registered board and crease, verified opening and table clearance, and measurements of friction, tab compression, required hinge torque and real payload. Fit and test the props separately. Calibrate the actual arm, camera and workspace, and obtain a supervised hardware setup and stop procedure. The demo has no hardware mode. Do not replay these simulated joint targets on a real arm.
