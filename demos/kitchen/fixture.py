# Adapted from Hebbian Robotics examples/mujoco_sim/run.py (Apache-2.0).
import os
import sys
import time

import kitchen_scene as kitchen  # isort: skip
import io
from pathlib import Path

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
    scene_name,
)
from sim_plant import PlantArm, serve_plants


def main(socket_directory: Path):
    output = Path(os.environ["KITCHEN_OUT"])
    configs = load_server_arms(socket_directory)
    model, data, settings = kitchen.build(configs, Path.cwd())
    (output / "fixture.json").write_text(configs["arm"].model_dump_json(indent=2))
    trace = kitchen.Measurements(model, output)
    deadline = time.monotonic() + 90

    def tick():
        if time.monotonic() > deadline:
            raise TimeoutError("Kitchen simulator time limit reached")
        trace.sample(data)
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
        "overview": kitchen.view(configs),
        **wrist_cameras,
    }

    def render(camera: str) -> bytes:
        nonlocal renderer
        # Created on first use, on this thread, which owns the GL context.
        if renderer is None:
            renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH, max_geom=12000)
        snapshot = camera_snapshot(model, data)
        renderer.update_scene(snapshot, camera=camera_views[camera])
        encoded = io.BytesIO()
        Image.fromarray(renderer.render()).save(encoded, format="JPEG", quality=85)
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
    main(Path(sys.argv[1]))
