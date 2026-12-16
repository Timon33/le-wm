"""Render one frame from every camera in a config and save it as a grid.

Cheap sanity check before committing to a multi-hour, multi-GB dataset
generation run: it shows exactly what each camera in the YAML sees, so a
mis-specified `pos`/`xyaxes` is caught in seconds rather than after the render.

Usage:
    python scripts/preview_cameras.py --config config/data/ogb_cube_novel_view.yaml
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel.policy import BasePolicy  # noqa: E402

from src.multiview_env import register_multiview_env  # noqa: E402


class RandomPolicy(BasePolicy):
    """Uniform random actions — only used to nudge the arm off its reset pose."""

    def __init__(self, seed: int | None = None, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self._rng = np.random.default_rng(seed)

    def set_seed(self, seed: int | None) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def set_env(self, env):
        self.env = env

    def get_action(self, obs, **kwargs):
        return self._rng.uniform(-1.0, 1.0, size=self.env.action_space.shape).astype(
            np.float32
        )


class OraclePolicy(BasePolicy):
    """Scripted OGBench cube oracle — actually picks up and moves the cube.

    Used to render a meaningful manipulation state (e.g. gripper grasping the
    cube) rather than the random arm jitter of ``RandomPolicy``. Reads the full
    privileged info directly from the underlying env because ``World`` strips
    the yaw keys the oracle needs from ``world.infos``.
    """

    def __init__(self, seed: int | None = None, **kwargs):
        super().__init__(seed=seed, **kwargs)

    def set_seed(self, seed: int | None) -> None:
        self.seed = seed

    def set_env(self, env):
        from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

        self.env = env
        self._single = env.unwrapped.envs[0].unwrapped
        self._oracle = CubeMarkovOracle(env=self._single)
        self._started = False

    def get_action(self, obs, **kwargs):
        info = self._single.compute_ob_info()
        if not self._started:
            self._oracle.reset(None, info)
            self._started = True
        action = np.asarray(self._oracle.select_action(None, info), dtype=np.float32)
        return action.reshape(self.env.action_space.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--out", type=str, default="figures/camera_preview.png")
    parser.add_argument(
        "--policy",
        choices=["random", "oracle"],
        default="random",
        help="'random' jitters the arm off its reset pose; 'oracle' runs the "
        "scripted cube pick-and-place and stops once the gripper has grasped "
        "the cube near the surface.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="For 'random', number of steps to take before rendering. For "
        "'oracle', a cap on steps before rendering regardless of grasp state "
        "(0 means use a sensible default).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--border",
        type=int,
        default=4,
        help="Width in pixels of the white separator between views.",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        camera_config = yaml.safe_load(f)["cameras"]

    env_id = "swm/CameraPreview-v0"
    register_multiview_env(env_id, camera_config, max_episode_steps=200)

    world = swm.World(
        env_name=env_id,
        image_shape=(224, 224),
        num_envs=1,
        multiview=True,
        mode="data_collection",
        max_episode_steps=200,
        visualize_info=False,
        terminate_at_goal=False,
    )
    if args.policy == "oracle":
        world.set_policy(OraclePolicy(seed=args.seed))
        world.reset(args.seed)
        single = world.envs.unwrapped.envs[0].unwrapped
        cap = args.steps or 150
        for _ in range(cap):
            world.step()
            info = single.compute_ob_info()
            effector_z = float(info["proprio/effector_pos"][2])
            block_z = float(info["privileged/block_0_pos"][2])
            holding = float(info["proprio/gripper_contact"]) > 0.5
            # Cube grasped (contact) and just lifted off the surface, with the
            # effector still low — "close to the surface and holding the cube".
            if holding and block_z > 0.03 and effector_z < 0.12:
                break
    else:
        world.set_policy(RandomPolicy(seed=args.seed))
        world.reset(args.seed)
        for _ in range(args.steps):
            world.step()

    names = sorted(camera_config.keys())
    frames = []
    for name in names:
        frame = world.infos[f"pixels.{name}"][0]
        if frame.ndim > 3:
            frame = frame[-1]
        frames.append(frame)

    h, w = frames[0].shape[:2]
    border = args.border
    n = len(frames)
    canvas = Image.new("RGB", (n * w + (n - 1) * border, h), (0, 0, 0))
    for i, frame in enumerate(frames):
        canvas.paste(Image.fromarray(frame), (i * (w + border), 0))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Wrote {out_path} ({len(frames)} cameras: {', '.join(names)})")

    world.close()


if __name__ == "__main__":
    raise SystemExit(main())
