"""Refresh both camera views on an already running local simulator, without motion."""

import argparse
import asyncio
import os
from pathlib import Path

from hebbian_rua import RuaClient

from simulator import ARTIFACTS, save_snapshots


async def capture(port: int, output: Path):
    os.environ.pop("RUA_ROBOT", None)
    async with asyncio.timeout(20), RuaClient(f"http://127.0.0.1:{port}") as client:
        state = await client.state()
        if state.robot != "so101-mujoco" or len(state.arms) != 1:
            raise RuntimeError("Expected a single simulated MuJoCo arm.")
        print(state.robot, state.arms[0].measured_joints)
        await save_snapshots(client, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8792, type=int)
    asyncio.run(capture(parser.parse_args().port, ARTIFACTS / "latest"))
