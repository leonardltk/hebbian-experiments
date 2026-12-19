# Adapted from Hebbian Robotics examples/mujoco_sim/run.py (Apache-2.0).
from duet_scene import ds, DuetInk, make_scene  # isort: skip
import io
from pathlib import Path

import cyclopts
from arm_config import load_server_arms
from camera_server import CAMERA_SOCKET_NAME, CameraServer
from mujoco_runtime import mujoco
from PIL import Image
from scene import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    camera_snapshot,
    command_delay_seconds,
    overview_camera,
    scene_name,
)
from sim_plant import PlantArm, serve_plants

CLI_HELP = """Development fixture for plant transport, control and camera validation.

Start the server with a simulation profile, then run this fixture with the
same socket directory. It supplies one overview and each arm's
wrist camera. Users own their simulator; see docs/simulators.md for the public
adapter contract.
"""

command_line = cyclopts.App(help=CLI_HELP)


@command_line.default
def main(socket_directory: Path) -> None:
    configs = load_server_arms(socket_directory)
    model, data, settings = make_scene(configs)
    ink = DuetInk(model, ds.OUT)
    # Rebuild the exact scene for a local motion replay without persisting server records.
    import json

    (ds.OUT / "scene.json").write_text(
        json.dumps({arm: c.model_dump(mode="json") for arm, c in configs.items()})
    )

    def tick():
        ink.sample(data)
        cameras.serve_pending()

    renderer: mujoco.Renderer | None = None

    # Each arm's wrist camera rides on its gripper: "wrist" for one arm,
    # "<arm>_wrist" for several. The scene names it "<arm>_wrist".
    wrist_cameras = {
        WRIST_CAMERA_NAME
        if len(configs) == 1
        else scene_name(arm, WRIST_CAMERA_NAME): scene_name(arm, WRIST_CAMERA_NAME)
        for arm in configs
    }

    camera_views: dict[str, mujoco.MjvCamera | str] = {
        "overview": overview_camera(configs),
        **wrist_cameras,
        **{arm + "_page": arm + "_page" for arm in configs},
    }

    overview = camera_views["overview"]
    overview.lookat[:] = [0.175, 0, 0.09]
    overview.distance = 0.76
    overview.azimuth = -8
    overview.elevation = -49

    def render(camera: str) -> bytes:
        nonlocal renderer
        # Created on first use, on this thread, which owns the GL context.
        if renderer is None:
            renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH, max_geom=12000)
        snapshot = camera_snapshot(model, data)
        renderer.update_scene(snapshot, camera=camera_views[camera])
        ink.paint(renderer.scene)
        ink.save()
        encoded = io.BytesIO()
        Image.fromarray(renderer.render()).save(encoded, format="JPEG", quality=94)
        return encoded.getvalue()

    cameras = CameraServer(
        socket_directory / CAMERA_SOCKET_NAME,
        sorted(camera_views),
        render,
    )
    arms = {}
    for arm, config in configs.items():
        if config.sim_plant is None:
            raise ValueError(f"{arm}: server did not configure a simulator plant")
        scene_joints = [scene_name(arm, name) for name in config.server.joint_names]
        gripper = (
            scene_name(arm, settings.gripper_joint)
            if config.simulation_model.gripper_force_fraction is not None
            else None
        )
        arms[arm] = PlantArm(
            joint_names=scene_joints,
            controller_joint_names=config.driven_joints,
            actuator_names=scene_joints,
            gripper_joint=gripper,
            gripper_actuator=gripper,
            effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(
                settings.rated_actuator_force
            ),
            reported_load_percent_per_radian_of_lead=config.reported_load_percent_per_radian_of_lead,
            command_delay_seconds=command_delay_seconds(model, arm),
            step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
        )
    try:
        serve_plants(model, data, arms, socket_directory, after_step=tick)
    finally:
        cameras.close()
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    command_line()
