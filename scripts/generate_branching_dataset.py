"""Generate a dataset of short episodes that all branch from the same initial state.

Each episode is exactly ``episode_steps + 1`` frames long:
    frame 0  -> the SAME fixed initial observation for every episode
    action 0 -> a random action  -> frame 1
    action 1 -> a random action  -> frame 2
    ...
    action N -> a random action  -> frame N+1  (different per episode)

With the default ``--episode_steps 5`` this yields 6-frame episodes where the
first observation is identical across all episodes and the remaining frames
diverge because of independent random actions.

The script reuses ``RobustWorld`` (signal handling, retry logic, HDF5 layout,
episode_idx injection) from ``scripts/generate_dataset.py`` so the output is
byte-compatible with the existing multiview datasets and can be loaded by
``src/utils.LazyMergeHDF5Dataset``.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from loguru import logger as logging

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_dataset import RobustWorld  # noqa: E402

from src.multiview_env import register_multiview_env  # noqa: E402
from stable_worldmodel.policy import BasePolicy  # noqa: E402


class RandomPolicy(BasePolicy):
    """Policy that emits uniform random actions in ``[-1, 1]^action_dim``."""

    def __init__(self, seed: int | None = None, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self._rng = np.random.default_rng(seed)

    def set_seed(self, seed: int | None) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def set_env(self, env):
        self.env = env

    def get_action(self, obs, **kwargs):
        assert hasattr(self, "env"), "Environment not set for the policy"
        act_shape = self.env.action_space.shape
        actions = self._rng.uniform(-1.0, 1.0, size=act_shape).astype(np.float32)
        return actions


class BranchingWorld(RobustWorld):
    """``RobustWorld`` variant that pins every reset to a fixed initial state.

    The first reset captures the simulator ``qpos``/``qvel`` of env 0. Every
    subsequent reset (initial + per-episode) restores that exact state with no
    domain randomization so the first observation of every episode is identical.
    """

    def __init__(self, *args, fixed_seed: int = 42, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixed_seed = fixed_seed
        self._init_state: np.ndarray | None = None

    def _capture_init_state(self) -> np.ndarray:
        base_env = self.envs.envs[0].unwrapped  # type: ignore[attr-defined]
        qpos = base_env.data.qpos.copy()
        qvel = base_env.data.qvel.copy()
        state = np.concatenate([qpos, qvel]).astype(np.float64)
        self._init_state = state
        logging.info(f"Captured fixed initial state (qpos+qvel, len={state.shape[0]}).")
        return state

    def _fixed_options(self) -> dict:
        opts: dict = {"variation": []}
        if self._init_state is not None:
            opts["state"] = self._init_state
        return opts

    def reset(self, seed=None, options=None):
        merged = self._fixed_options()
        if options:
            merged.update(options)
        return super().reset(seed=self._fixed_seed, options=merged)

    def _reset_single_env(self, env_idx, seed=None, options=None):
        merged = self._fixed_options()
        if options:
            merged.update(options)
        super()._reset_single_env(env_idx, seed=self._fixed_seed, options=merged)


def _format_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} PB"


def _print_summary(
    dataset_name, path, episodes_done, episodes_total, total_frames, file_size
):
    print()
    print("=" * 50)
    print("  Branching Dataset Generation Summary")
    print("=" * 50)
    print(f"  Dataset:     {dataset_name}")
    print(f"  File:        {path}")
    print(f"  Episodes:    {episodes_done}/{episodes_total}")
    print(f"  Frames/ep:   {total_frames // max(episodes_done, 1)}")
    print(f"  Total frames:{total_frames:,}")
    print(f"  File size:   {_format_size(file_size)}")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a branching dataset: every episode starts from the same "
            "fixed initial state and applies independent random actions."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to camera config YAML file (e.g. config/data/ogb_cube.yaml).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of branching episodes to record.",
    )
    parser.add_argument(
        "--episode_steps",
        type=int,
        default=5,
        help="Number of env steps per episode (frames = episode_steps + 1).",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="fixed_init_random_100",
        help="Name of output dataset (saved as <name>.h5).",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=1,
        help="Number of parallel environments. Keep 1 for strict fixed-init.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Output directory. Defaults to $STABLEWM_HOME.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed (used for both env reset and random policy).",
    )
    parser.add_argument(
        "--policy_seed",
        type=int,
        default=None,
        help="Separate seed for the random policy. Defaults to --seed + 1.",
    )
    args = parser.parse_args()

    if args.num_envs != 1:
        logging.warning(
            "num_envs > 1: only env 0's initial state is captured and replayed "
            "to all envs. Use num_envs=1 for a strict single fixed init."
        )

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    camera_config = config.get("cameras", {})
    if not camera_config:
        print("Warning: No cameras defined in config. Using defaults.")

    env_id = "swm/DynamicMultiviewCube-v0"
    register_multiview_env(env_id, camera_config, max_episode_steps=args.episode_steps)

    is_multiview = len(camera_config) > 1
    frames_per_ep = args.episode_steps + 1
    print(
        f"Initializing BranchingWorld '{env_id}' "
        f"(num_envs={args.num_envs}, multiview={is_multiview}, "
        f"frames/ep={frames_per_ep}, episodes={args.episodes})..."
    )

    world = BranchingWorld(
        env_name=env_id,
        image_shape=(224, 224),
        num_envs=args.num_envs,
        multiview=is_multiview,
        mode="data_collection",
        max_episode_steps=args.episode_steps,
        visualize_info=False,
        terminate_at_goal=False,
        fixed_seed=args.seed,
    )

    # First reset with no state override to capture the canonical init state.
    world.reset(seed=args.seed, options={"variation": []})
    world._capture_init_state()

    policy_seed = args.policy_seed if args.policy_seed is not None else args.seed + 1
    policy = RandomPolicy(seed=policy_seed)
    world.set_policy(policy)

    print(f"Recording branching dataset '{args.dataset_name}'...")
    result = world.record_dataset(
        dataset_name=args.dataset_name,
        episodes=args.episodes,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )

    world.close()

    path = Path(result["path"])
    _print_summary(
        dataset_name=args.dataset_name,
        path=path,
        episodes_done=result["episodes_done"],
        episodes_total=result["episodes_total"],
        total_frames=result["total_frames"],
        file_size=path.stat().st_size if path.exists() else 0,
    )

    return 1 if result["interrupted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
