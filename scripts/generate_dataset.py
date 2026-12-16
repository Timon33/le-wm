import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import signal
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import yaml
from loguru import logger as logging
from tqdm import tqdm

# Importable as `python scripts/generate_dataset.py` from anywhere, without
# relying on the package being pip-installed into the active venv.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel.data.utils import get_cache_dir  # noqa: E402
from stable_worldmodel.envs.ogbench.expert_policy import (  # noqa: E402
    ExpertPolicy as OGBExpertPolicy,
)

from src.multiview_env import register_multiview_env  # noqa: E402


@dataclass
class RecordingState:
    """Manages the mutable state of a dataset recording session."""

    n_ep_recorded: int = 0
    global_step_ptr: int = 0
    interrupted: bool = False
    initialized: bool = False
    seed: int | None = None
    episode_buffers: list[defaultdict] = field(default_factory=list)
    env_retry_counts: np.ndarray = field(default_factory=lambda: np.array([]))


class CustomExpertPolicy(OGBExpertPolicy):
    def __init__(self, dataset_type="play", **kwargs):
        # play -> plan_oracle
        # noisy/expert -> markov_oracle
        policy_type = "plan_oracle" if dataset_type == "play" else "markov_oracle"
        super().__init__(policy_type=policy_type, **kwargs)
        self.dataset_type = dataset_type

    def set_env(self, env):
        self.env = env
        self._set_oracle_agents()

        # p_stack and xi will be initialized per-episode in get_action
        self._p_stack = np.zeros(self.env.num_envs)
        self._xi = np.zeros(self.env.num_envs)
        self._agents = [None] * self.env.num_envs

    def get_action(self, info_dict, **kwargs):
        assert hasattr(self, "env"), "Environment not set for the policy"

        base_env = self.env.unwrapped
        if hasattr(base_env, "envs"):
            envs = [e.unwrapped for e in base_env.envs]
        else:
            envs = [base_env]

        act_shape = self.env.action_space.shape
        actions = np.zeros(act_shape, dtype=np.float32)

        for i, env in enumerate(envs):
            info = {k: v[i][0] for k, v in info_dict.items() if not k.startswith("_")}

            # new episode resets
            if info["step_idx"] == 0:
                self._p_stack[i] = self._get_cube_stack_prob()
                if self.type == "markov_oracle":
                    # Sample action noise level for this episode
                    self._xi[i] = self.rng.uniform(0, self.action_noise)

                self._agents[i] = self._oracle_agents[info["privileged/target_task"]][i]
                self._agents[i].reset(None, info)

            # action logic
            if self.rng.uniform(0, 1) < self.p_random_action:
                action = env.action_space.sample()
            else:
                action = self._agents[i].select_action(None, info)
                action = np.array(action)
                if self.type == "markov_oracle":
                    # Official OGBench noise scaling for Markov policies
                    xi = self._xi[i]
                    noise_scale = [xi, xi, xi, xi * 3, xi * 10]
                    action = action + self.rng.normal(0, noise_scale, action.shape)

            action = np.clip(action, -1, 1)
            actions[i] = action

            # Re-targeting logic
            if self._agents[i].done:
                if self.dataset_type != "expert":
                    # play/noisy: immediate re-targeting
                    agent_ob, agent_info = env.unwrapped.set_new_target(
                        p_stack=self._p_stack[i]
                    )
                    self._agents[i] = self._oracle_agents[
                        agent_info["privileged/target_task"]
                    ][i]
                    self._agents[i].reset(agent_ob, agent_info)
                else:
                    # expert: stay stationary (idling)
                    # The oracle will continue to provide "done" and usually small/zero actions
                    pass

        return actions


def _format_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} PB"


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


def _print_summary(
    dataset_name: str,
    path: Path,
    episodes_done: int,
    episodes_total: int,
    total_frames: int,
    elapsed: float,
    interrupted: bool,
):
    pct = episodes_done / episodes_total * 100 if episodes_total > 0 else 0
    file_size = path.stat().st_size if path.exists() else 0
    status = "Interrupted" if interrupted else "Complete"

    print()
    print("=" * 50)
    print("  Dataset Generation Summary")
    print("=" * 50)
    print(f"  Dataset:     {dataset_name}")
    print(f"  File:        {path}")
    print(f"  Episodes:    {episodes_done}/{episodes_total} ({pct:.1f}%)")
    print(f"  Frames:      {total_frames:,}")
    print(f"  File size:   {_format_size(file_size)}")
    print(f"  Time:        {_format_duration(elapsed)}")
    if episodes_done > 0 and elapsed > 0:
        rate = episodes_done / elapsed
        print(f"  Rate:        {rate:.2f} eps/s")
    print(f"  Status:      {status}")
    print("=" * 50)

    if interrupted and episodes_done < episodes_total:
        print()
        print("  Resume by re-running the same command.")
        print("  Existing episodes will be kept and new ones appended.")


class RobustWorld(swm.World):
    MAX_STEP_RETRIES = 3
    MAX_WRITE_RETRIES = 3

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stop_requested = False
        self._original_sigint = None
        self._original_sigterm = None

    def _handle_signal(self, signum, frame):
        sig_name = signal.Signals(signum).name
        logging.warning(
            f"Received {sig_name}, finishing current episode then stopping..."
        )
        self._stop_requested = True

    def _install_signal_handlers(self):
        self._original_sigint = signal.getsignal(signal.SIGINT)
        self._original_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _restore_signal_handlers(self):
        if self._original_sigint is not None:
            signal.signal(signal.SIGINT, self._original_sigint)
        if self._original_sigterm is not None:
            signal.signal(signal.SIGTERM, self._original_sigterm)

    def record_dataset(
        self,
        dataset_name: str,
        episodes: int = 10,
        seed: int | None = None,
        cache_dir: os.PathLike | str | None = None,
        options: dict | None = None,
    ) -> dict:
        if self._history_size > 1:
            raise NotImplementedError(
                "Frame history > 1 not supported for dataset recording."
            )

        path = Path(cache_dir or get_cache_dir()) / f"{dataset_name}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)

        self.terminateds = np.zeros(self.num_envs, dtype=bool)
        self.truncateds = np.zeros(self.num_envs, dtype=bool)

        h5_kwargs = {
            "name": str(path),
            "mode": "a" if path.exists() else "w",
            "libver": "latest",
        }

        if not path.exists():
            h5_kwargs.update({"fs_strategy": "page", "fs_page_size": 4 * 1024 * 1024})

        self._stop_requested = False
        self._install_signal_handlers()

        start_time = time.monotonic()
        state = RecordingState(
            episode_buffers=[defaultdict(list) for _ in range(self.num_envs)],
            env_retry_counts=np.zeros(self.num_envs, dtype=int),
        )

        try:
            with h5py.File(**h5_kwargs) as f:
                f.swmr_mode = True
                self._init_recording_state(f, state, seed)

                self.reset(state.seed, options=options)
                state.seed = (
                    None if state.seed is None else (state.seed + self.num_envs)
                )
                self._dump_step_data(state.episode_buffers)

                with tqdm(
                    total=episodes,
                    initial=state.n_ep_recorded,
                    desc="Recording",
                    unit="ep",
                ) as pbar:
                    while state.n_ep_recorded < episodes:
                        if self._stop_requested:
                            state.interrupted = True
                            logging.warning(
                                "Stop requested, exiting after current episode."
                            )
                            break

                        if not self._safe_step(state, options):
                            continue

                        self._process_finished_episodes(
                            f, state, episodes, pbar, options, start_time, path
                        )

        except Exception as e:
            logging.error(f"Fatal error during recording: {e}")
            state.interrupted = True
        finally:
            self._restore_signal_handlers()

        elapsed = time.monotonic() - start_time
        logging.info(f"Recording done. Total frames: {state.global_step_ptr}")

        _print_summary(
            dataset_name=dataset_name,
            path=path,
            episodes_done=state.n_ep_recorded,
            episodes_total=episodes,
            total_frames=state.global_step_ptr,
            elapsed=elapsed,
            interrupted=state.interrupted,
        )

        return {
            "dataset_name": dataset_name,
            "path": str(path),
            "episodes_done": state.n_ep_recorded,
            "episodes_total": episodes,
            "total_frames": state.global_step_ptr,
            "elapsed": elapsed,
            "interrupted": state.interrupted,
        }

    def _init_recording_state(
        self, f: h5py.File, state: RecordingState, seed: int | None
    ):
        if "ep_len" in f:
            state.n_ep_recorded = f["ep_len"].shape[0]
            state.global_step_ptr = (
                int(f["ep_offset"][-1] + f["ep_len"][-1])
                if state.n_ep_recorded > 0
                else 0
            )
            state.initialized = True
            state.seed = None if seed is None else (seed + state.n_ep_recorded)
            logging.info(f"Resuming: {state.n_ep_recorded} episodes already on disk.")
        else:
            state.n_ep_recorded = 0
            state.global_step_ptr = 0
            state.initialized = False
            state.seed = seed

    def _safe_step(self, state: RecordingState, options: dict | None) -> bool:
        try:
            self.step()
            state.env_retry_counts[:] = 0
            self._dump_step_data(state.episode_buffers)
            return True
        except Exception as e:
            logging.error(f"Step error: {e}")
            for i in range(self.num_envs):
                state.env_retry_counts[i] += 1
                if state.env_retry_counts[i] > self.MAX_STEP_RETRIES:
                    logging.warning(
                        f"Env {i} failed {state.env_retry_counts[i]} times, "
                        f"resetting and skipping episode."
                    )
                    state.episode_buffers[i].clear()
                    self.terminateds[i] = False
                    self.truncateds[i] = False
                    n_seed = (
                        None
                        if state.seed is None
                        else (state.seed + state.n_ep_recorded + i)
                    )
                    try:
                        self._reset_single_env(i, n_seed, options)
                        self._dump_step_data(state.episode_buffers, env_idx=i)
                    except Exception:
                        logging.error(f"Env {i} reset also failed, skipping.")
                    state.env_retry_counts[i] = 0
            return False

    def _process_finished_episodes(
        self,
        f: h5py.File,
        state: RecordingState,
        episodes: int,
        pbar: tqdm,
        options: dict | None,
        start_time: float,
        path: Path,
    ):
        for i in range(self.num_envs):
            if self.terminateds[i] or self.truncateds[i]:
                self._finalize_episode(f, state, i, pbar)

                elapsed = time.monotonic() - start_time
                pbar.set_postfix(
                    frames=state.global_step_ptr,
                    eps_s=f"{state.n_ep_recorded / elapsed:.2f}"
                    if elapsed > 0
                    else "0",
                    size=_format_size(path.stat().st_size if path.exists() else 0),
                    elapsed=_format_duration(elapsed),
                )

                if state.n_ep_recorded >= episodes or self._stop_requested:
                    if self._stop_requested:
                        state.interrupted = True
                    break

                n_seed = (
                    None if state.seed is None else (state.seed + state.n_ep_recorded)
                )
                self._reset_single_env(i, n_seed, options)
                self._dump_step_data(state.episode_buffers, env_idx=i)

    def _finalize_episode(
        self, f: h5py.File, state: RecordingState, env_idx: int, pbar: tqdm
    ):
        finished_ep = self._handle_done_ep(
            state.episode_buffers, env_idx, state.n_ep_recorded
        )

        # Ensure episode_idx is present for partitioning/splitting
        if "step_idx" in finished_ep:
            ep_len = len(finished_ep["step_idx"])
            finished_ep["episode_idx"] = np.full(
                ep_len, state.n_ep_recorded, dtype=np.int32
            )

        if not state.initialized:
            self._init_h5_datasets(f, finished_ep)
            state.initialized = True

        written = False
        for attempt in range(self.MAX_WRITE_RETRIES):
            try:
                steps_written = self._write_episode(
                    f, finished_ep, state.global_step_ptr
                )
                state.global_step_ptr += steps_written
                state.n_ep_recorded += 1
                pbar.update(1)
                written = True
                break
            except Exception as e:
                logging.error(
                    f"Write attempt {attempt + 1}/{self.MAX_WRITE_RETRIES} failed: {e}"
                )
                if attempt < self.MAX_WRITE_RETRIES - 1:
                    time.sleep(1)

        if not written:
            logging.error(
                f"Failed to write episode after {self.MAX_WRITE_RETRIES} attempts, skipping."
            )

        f.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Generate a multiview dataset with robust error handling."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to camera config YAML file.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to record.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="custom_multiview_expert",
        help="Name of output dataset.",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=1,
        help="Number of parallel environments for faster generation.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Output directory for the dataset. Defaults to $STABLEWM_HOME.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--max_episode_steps",
        type=int,
        default=200,
        help="Maximum steps per episode before truncation.",
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        default="play",
        choices=["play", "noisy", "expert"],
        help="Type of dataset to generate (play, noisy, expert).",
    )
    parser.add_argument(
        "--action_noise",
        type=float,
        default=0.3,
        help="Action noise level (xi). Default 0.3 matches official noisy/expert.",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    camera_config = config.get("cameras", {})
    if not camera_config:
        print("Warning: No cameras defined in config. Using defaults.")

    env_id = "swm/DynamicMultiviewCube-v0"
    register_multiview_env(
        env_id, camera_config, max_episode_steps=args.max_episode_steps
    )

    is_multiview = len(camera_config) > 1
    print(
        f"Initializing world with environment '{env_id}' ({args.num_envs} envs, multiview={is_multiview}, type={args.dataset_type})..."
    )
    world = RobustWorld(
        env_name=env_id,
        image_shape=(224, 224),
        num_envs=args.num_envs,
        multiview=is_multiview,
        mode="data_collection",
        max_episode_steps=args.max_episode_steps,
        visualize_info=False,
        terminate_at_goal=False,  # Allow idling at goal
    )

    print(
        f"Setting custom expert policy ({args.dataset_type}) for dataset generation..."
    )
    policy = CustomExpertPolicy(
        dataset_type=args.dataset_type, action_noise=args.action_noise
    )
    world.set_policy(policy)

    print(f"Recording dataset '{args.dataset_name}' for {args.episodes} episodes...")
    result = world.record_dataset(
        dataset_name=args.dataset_name,
        episodes=args.episodes,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )

    world.close()

    if result["interrupted"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
