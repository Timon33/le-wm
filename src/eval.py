import os

os.environ["MUJOCO_GL"] = "egl"

import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf

import stable_worldmodel as swm

from module import SIGReg
from src.train import initialize_world_model, lejepa_forward
from src.env_utils import make_multiview_world, stack_multiview_pixels
from src.utils import (
    get_checkpoint_path,
    get_column_normalizer,
    get_val_dataset,
    load_eval_frame,
)
from src.video_utils import create_videos


_START_TIME = time.time()


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def log(msg: str) -> None:
    """Print a wall-clock-stamped progress line.

    Large evals run for hours and are usually watched through a log file or a
    log stream, so every line is stamped with elapsed time and flushed.
    """
    print(f"[eval +{_fmt_duration(time.time() - _START_TIME)}] {msg}", flush=True)


def setup_dataset_and_stats(cfg: DictConfig):
    # Build the validation dataset (with transforms) and val clip indices.
    # Reuses get_val_dataset so eval shares the same dataset/transform setup as
    # the latent probe, instead of constructing full train+val data loaders.
    dataset, val_indices = get_val_dataset(cfg)

    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    ep_offsets = dataset.offsets
    all_ep_idx = np.array(dataset.get_col_data(col_name))
    episode_id_map = all_ep_idx[ep_offsets]
    id_to_rank = {ep_id: rank for rank, ep_id in enumerate(episode_id_map)}

    # Unique episode IDs present only in the validation split
    val_ep_ranks = [dataset.clip_indices[i][0] for i in val_indices]
    ep_indices = np.unique(episode_id_map[val_ep_ranks])

    log(
        f"Dataset: {len(dataset)} clips total, {len(val_indices)} in the "
        f"validation subset, {ep_indices.shape[0]} unique validation episodes"
    )

    action_normalizer = get_column_normalizer(dataset, "action")

    return dataset, ep_indices, action_normalizer, col_name, id_to_rank


def setup_solver(cfg: DictConfig, jepa: torch.nn.Module, env):
    solver = hydra.utils.instantiate(cfg.solver, model=jepa)
    plan_config = swm.PlanConfig(**cfg.plan_config)
    solver.configure(
        action_space=env.action_space, n_envs=env.num_envs, config=plan_config
    )
    return solver


def _index_episodes(
    ep_idx_data: np.ndarray, ep_ids
) -> dict[int, np.ndarray]:
    """Map each requested episode ID to its ascending row positions.

    Built from a single argsort rather than one boolean scan per episode: with
    a few thousand eval episodes over a multi-million-row column the per-episode
    scan alone dominates eval startup.
    """
    order = np.argsort(ep_idx_data, kind="stable")
    sorted_ids = ep_idx_data[order]
    ep_ids = np.asarray(ep_ids)
    starts = np.searchsorted(sorted_ids, ep_ids, side="left")
    ends = np.searchsorted(sorted_ids, ep_ids, side="right")
    return {
        int(ep_id): order[start:end]
        for ep_id, start, end in zip(ep_ids, starts, ends)
    }


def _get_valid_episode_ids(
    dataset, ep_indices, col_name, history_size, frameskip, goal_offset
):
    """Filter to episodes long enough to provide history and a future goal frame.

    Returns the filtered episode IDs along with the cached episode-index column
    (used for fast per-episode lookups during sampling).
    """
    ep_idx_data = np.array(dataset.get_col_data(col_name))
    ep_positions = _index_episodes(ep_idx_data, ep_indices)
    min_start = (history_size - 1) * frameskip
    valid_ep_ids = [
        ep_id
        for ep_id in ep_indices
        if min_start < len(ep_positions[int(ep_id)]) - goal_offset - 1
    ]
    return valid_ep_ids, ep_idx_data


@dataclass
class EvalTask:
    """A single evaluation episode: which dataset episode, and where in it.

    Tasks are sampled up front for the whole eval and then materialized into
    GPU tensors one env-batch at a time, so the number of evaluation episodes
    is independent of how many simulators run in parallel.
    """

    ep_id: int
    ep_rank: int
    ep_len: int
    t_start_rel: int
    t_start_abs: int
    t_goal_rel: int
    t_goal_abs: int


def cache_callable_columns(cfg: DictConfig, dataset) -> dict[str, np.ndarray]:
    """Materialize the dataset columns read by the state-init callables.

    Hoisted out of per-batch sampling: these are full-length columns and
    re-reading them once per env batch would scale eval startup with the batch
    count.
    """
    callable_cols: dict[str, np.ndarray] = {}
    for callable_cfg in cfg.eval.callables:
        for arg_cfg in callable_cfg.args.values():
            if arg_cfg.get("in_dataset", True):
                col = arg_cfg.value
                if col not in callable_cols:
                    log(f"  caching dataset column '{col}'")
                    callable_cols[col] = np.array(dataset.get_col_data(col))
    return callable_cols


def build_eval_tasks(
    cfg: DictConfig, dataset, ep_indices, col_name, id_to_rank, num_eval, goal_offset
) -> list[EvalTask]:
    """Sample ``num_eval`` (episode, start time) pairs for the whole evaluation."""
    history_size = cfg.wm.history_size
    frameskip = cfg.data.dataset.frameskip

    log("Selecting evaluation episodes...")
    valid_ep_ids, ep_idx_data = _get_valid_episode_ids(
        dataset, ep_indices, col_name, history_size, frameskip, goal_offset
    )
    if not valid_ep_ids:
        log("Warning: No valid episodes found with sufficient length.")
        return []

    log(
        f"  {len(valid_ep_ids)}/{len(ep_indices)} validation episodes are long "
        f"enough for history_size={history_size}, frameskip={frameskip}, "
        f"goal_offset={goal_offset}"
    )

    ep_positions = _index_episodes(ep_idx_data, valid_ep_ids)

    rng = np.random.default_rng(cfg.seed)
    eval_ep_ids = rng.choice(valid_ep_ids, size=num_eval, replace=True)

    min_start = (history_size - 1) * frameskip
    tasks: list[EvalTask] = []
    for ep_id in eval_ep_ids:
        positions = ep_positions[int(ep_id)]
        ep_len = len(positions)

        max_start = ep_len - goal_offset - 1
        t_start_rel = int(rng.integers(min_start, max_start))
        t_goal_rel = min(ep_len - 1, t_start_rel + goal_offset)

        tasks.append(
            EvalTask(
                ep_id=int(ep_id),
                ep_rank=int(id_to_rank[ep_id]),
                ep_len=ep_len,
                t_start_rel=t_start_rel,
                t_start_abs=int(positions[t_start_rel]),
                t_goal_rel=t_goal_rel,
                t_goal_abs=int(positions[t_goal_rel]),
            )
        )

    log(
        f"  sampled {len(tasks)} eval episodes drawn from "
        f"{len(np.unique(eval_ep_ids))} distinct episodes"
    )
    return tasks


def materialize_initial_conditions(
    cfg: DictConfig,
    dataset,
    tasks: list[EvalTask],
    callable_cols: dict[str, np.ndarray],
    device: str,
    with_expert_pixels: bool = True,
) -> dict:
    """Load goal/history/expert frames for one batch of tasks.

    ``with_expert_pixels`` is skipped once the video budget is exhausted: the
    expert rollout is ``goal_offset + 1`` frames per env and is only ever used
    for video rendering.
    """
    frameskip = cfg.data.dataset.frameskip
    history_size = cfg.wm.history_size
    goal_offset = cfg.eval.goal_offset_steps

    goal_frames = []
    history_frames = []
    history_actions = []
    expert_pixels = []
    initial_states = []

    for task in tasks:
        ep_rank, ep_len = task.ep_rank, task.ep_len

        # 1. Goal frame
        goal_data = load_eval_frame(
            dataset, ep_rank, task.t_goal_rel, frameskip, ep_len
        )
        goal_frames.append(goal_data["pixels"])

        # 2. History (oldest -> newest)
        h_frames = []
        h_actions = []
        for h in range(history_size):
            t_h_rel = max(0, task.t_start_rel - (history_size - 1 - h) * frameskip)
            h_data = load_eval_frame(dataset, ep_rank, t_h_rel, frameskip, ep_len)
            h_frames.append(h_data["pixels"])
            h_actions.append(h_data["action"])
        history_frames.append(torch.stack(h_frames))
        history_actions.append(torch.stack(h_actions))

        # 3. Callable state-init args
        state_args = {}
        for callable_cfg in cfg.eval.callables:
            args = {}
            for arg_name, arg_cfg in callable_cfg.args.items():
                if arg_cfg.get("in_dataset", True):
                    time_idx = (
                        task.t_goal_abs
                        if arg_cfg.get("use_goal", False)
                        else task.t_start_abs
                    )
                    args[arg_name] = callable_cols[arg_cfg.value][time_idx]
                else:
                    args[arg_name] = arg_cfg.value
            state_args[callable_cfg.method] = args
        initial_states.append(state_args)

        # 4. Expert rollout pixels (video only)
        if with_expert_pixels:
            e_frames = []
            for t in range(goal_offset + 1):
                e_data = load_eval_frame(
                    dataset, ep_rank, task.t_start_rel + t, frameskip, ep_len
                )
                e_frames.append(e_data["pixels"])
            expert_pixels.append(torch.stack(e_frames))

    initial_conditions = {
        # (B, 1, V, 3, H, W) -- the leading 1 is the solver's sample dim
        "goal_pixels": torch.stack(goal_frames).unsqueeze(1).to(device),
        # (B, T, V, 3, H, W)
        "pixel_history": torch.stack(history_frames).to(device),
        # (B, goal_offset + 1, V, 3, H, W) — kept on CPU until video creation
        "expert_pixels": torch.stack(expert_pixels) if with_expert_pixels else None,
        # (B, T, A * frameskip) -- already normalized by the dataset transform
        "action_history": torch.stack(history_actions).to(device),
        "states": initial_states,
    }
    return initial_conditions


def initialize_simulation(env, initial_states):
    env.reset()
    missing: set[str] = set()
    for i, state_args in enumerate(initial_states):
        for method, args in state_args.items():
            sub_env = env.envs[i].unwrapped
            if hasattr(sub_env, method):
                getattr(sub_env, method)(**args)
            else:
                missing.add(method)
    # Deduped: the same method is missing on every env, and with many batches
    # the per-env warning would drown the progress log.
    for method in sorted(missing):
        log(f"  Warning: env has no method {method}")


def perform_mpc_rollout(
    cfg: DictConfig,
    solver,
    world: swm.World,
    initial_conditions,
    action_normalizer,
    camera_config,
    collect_pixels: bool = True,
    progress_prefix: str = "",
) -> tuple[dict[str, np.ndarray], torch.Tensor | None]:
    """Run one batch of parallel MPC rollouts.

    Returns per-env records (not aggregates) so the caller can pool results
    across batches, plus the recorded pixels when ``collect_pixels`` is set.
    Pixel observations are the largest buffer in eval, so batches that will not
    produce a video skip collecting them entirely.
    """
    env = world.envs
    num_envs = env.num_envs
    eval_budget = cfg.eval.eval_budget
    frameskip = cfg.data.dataset.frameskip
    view_names = sorted(camera_config.keys())
    device = cfg.device

    # 1. Initialize buffers
    # Pixels: (B, T, V, 3, H, W), Actions: (B, T, A * frameskip)
    pixel_history = initial_conditions["pixel_history"].to(device)
    pixel_observations = []
    action_history = initial_conditions["action_history"].to(device)
    goal_pixels = initial_conditions["goal_pixels"].to(device)

    # Track completion and success
    dones = np.zeros(num_envs, dtype=bool)
    successes = np.zeros(num_envs, dtype=bool)
    # Env steps taken before the env terminated (budget if it never did) and
    # the step at which success first fired (-1 if never).
    episode_steps = np.full(num_envs, eval_budget, dtype=np.int64)
    success_step = np.full(num_envs, -1, dtype=np.int64)
    env_steps = 0
    t = 0

    plan_steps = eval_budget // frameskip
    log(
        f"{progress_prefix}rolling out {plan_steps} planning steps "
        f"({eval_budget} env steps) across {num_envs} envs"
    )
    for t in range(plan_steps):
        step_start = time.time()
        B = pixel_history.shape[0]
        next_action_block_norm: torch.Tensor | None = None

        if solver is not None:
            info_dict = {
                "pixels": pixel_history,
                "action": action_history,  # already normalized
                "goal": goal_pixels,
            }

            # a. Plan
            plan_outputs = solver.solve(info_dict)
            plan: torch.Tensor = plan_outputs["actions"].to(
                device
            )  # (B, T, A * frameskip)

            # b. Execute first action block
            next_action_block_norm = plan[:, 0]  # (B, A * frameskip)
            next_action_block = (
                action_normalizer.inverse(next_action_block_norm.view(B, frameskip, -1))
                .cpu()
                .numpy()
            )
        else:
            action_dim = action_history.shape[-1] // frameskip
            next_action_block = np.random.uniform(
                -1.0,
                1.0,
                size=(num_envs, frameskip, action_dim),
            ).astype(np.float32)

        # Mask actions for finished envs
        next_action_block[dones] = 0.0

        # c. Step environment frameskip times, recording a rendered frame per step
        new_pixels = None
        for step_i in range(frameskip):
            obs, reward, terminated, truncated, info = env.step(
                next_action_block[:, step_i]
            )
            env.unwrapped._autoreset_envs = np.zeros(num_envs, dtype=bool)
            env_steps += 1

            new_pixels = stack_multiview_pixels(info, view_names).squeeze(1).to(device)
            if collect_pixels:
                pixel_observations.append(new_pixels.cpu())

            step_success = None
            if "success" in info:
                step_success = np.asarray(info["success"]).ravel().astype(bool)
            elif "is_success" in info:
                step_success = np.asarray(info["is_success"]).ravel().astype(bool)

            if step_success is not None:
                first_success = step_success & ~successes
                success_step[first_success] = env_steps
                successes = np.logical_or(successes, step_success)

            step_done = np.logical_or(terminated, truncated)
            newly_done = step_done & ~dones
            episode_steps[newly_done] = env_steps
            dones = np.logical_or(dones, step_done)

            if dones.all():
                break

        # d. Update history with the latest rendered frame
        assert new_pixels is not None
        pixel_history = torch.cat(
            [pixel_history[:, 1:], new_pixels.unsqueeze(1)], dim=1
        )

        if next_action_block_norm is not None:
            action_history = torch.cat(
                [action_history[:, 1:], next_action_block_norm.unsqueeze(1)], dim=1
            )

        step_time = time.time() - step_start
        eta = step_time * (plan_steps - t - 1)
        log(
            f"{progress_prefix}  step {t + 1}/{plan_steps} "
            f"({_fmt_duration(step_time)}/step, ~{_fmt_duration(eta)} left) "
            f"success {int(successes.sum())}/{num_envs}, "
            f"done {int(dones.sum())}/{num_envs}"
        )

        if dones.all():
            log(f"{progress_prefix}  all envs finished at planning step {t + 1}")
            break

    records = {
        "success": successes,
        "episode_steps": episode_steps,
        "success_step": success_step,
    }
    observations = (
        torch.stack(pixel_observations, dim=1) if collect_pixels else None
    )
    return records, observations


def aggregate_metrics(records: dict[str, np.ndarray]) -> dict:
    """Pool per-episode records from every batch into the reported metrics."""
    success = records["success"].astype(bool)
    n = int(success.size)
    if n == 0:
        return {"num_evals": 0}

    episode_steps = records["episode_steps"].astype(float)
    solved_steps = records["success_step"].astype(float)[success]

    rate = float(success.mean())
    # Binomial standard error. Now that num_eval is decoupled from the VRAM
    # budget this is the number that says whether a gap between two runs is
    # real or just a small-sample artifact.
    stderr = float(np.sqrt(rate * (1.0 - rate) / n))

    return {
        "num_evals": n,
        "num_success": int(success.sum()),
        "success_rate": rate,
        "success_rate_stderr": stderr,
        "success_rate_ci95": [
            max(0.0, rate - 1.96 * stderr),
            min(1.0, rate + 1.96 * stderr),
        ],
        "avg_steps": float(episode_steps.mean()),
        "median_steps": float(np.median(episode_steps)),
        "avg_steps_to_success": (
            float(solved_steps.mean()) if solved_steps.size else float("nan")
        ),
    }


def log_results(
    cfg: DictConfig,
    metrics: dict,
    eval_time: float,
    records: dict[str, np.ndarray] | None = None,
):
    log("==== RESULTS ====")
    for key, value in metrics.items():
        log(f"  {key}: {value}")

    results_path = (
        Path(
            swm.data.utils.get_cache_dir(),
            "checkpoints",
            f"{cfg.run_name}",
            "results",
            cfg.data.policy,
        )
        / cfg.output.filename
    )
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs
        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")
        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {eval_time} seconds\n")
        if records is not None:
            f.write("==== PER-EPISODE ====\n")
            f.write("idx\tsuccess\tepisode_steps\tsuccess_step\n")
            for i, (succ, steps, s_step) in enumerate(
                zip(
                    records["success"],
                    records["episode_steps"],
                    records["success_step"],
                )
            ):
                f.write(f"{i}\t{int(succ)}\t{int(steps)}\t{int(s_step)}\n")

    log(f"Wrote results to {results_path}")


def run(cfg: DictConfig):
    if cfg.data.policy != "random":
        assert (
            cfg.plan_config.horizon * cfg.plan_config.action_block
            <= cfg.eval.eval_budget
        ), "Planning horizon must be smaller than or equal to eval_budget"

    num_eval = int(cfg.eval.num_eval)
    max_videos = int(cfg.eval.get("max_videos", 0))
    device = cfg.device

    # create world environment; never spin up more simulators than episodes
    cfg.data.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world, camera_config = make_multiview_world(
        cfg, num_envs=min(int(cfg.eval.num_envs), num_eval)
    )
    num_envs = world.envs.num_envs
    num_batches = math.ceil(num_eval / num_envs)

    log(
        f"Evaluating policy '{cfg.data.policy}' on {num_eval} episodes in "
        f"{num_batches} batch(es) of {num_envs} parallel envs "
        f"(eval_budget={cfg.eval.eval_budget}, "
        f"goal_offset={cfg.eval.goal_offset_steps})"
    )

    # 1. Setup Data
    dataset, ep_indices, action_normalizer, col_name, id_to_rank = (
        setup_dataset_and_stats(cfg)
    )
    action_normalizer.to(device)
    callable_cols = cache_callable_columns(cfg, dataset)

    # 2. Setup Model & Solver (or random policy)
    if cfg.data.policy == "random":
        solver = None
        log("Policy is 'random': skipping checkpoint load, no solver in use.")
    else:
        jepa = load_jepa_model(cfg)
        solver = setup_solver(cfg, jepa, world.envs)
        log(f"Solver ready: {type(solver).__name__}")

    # 3. Sample every evaluation episode up front, independent of num_envs
    tasks = build_eval_tasks(
        cfg,
        dataset,
        ep_indices,
        col_name,
        id_to_rank,
        num_eval,
        cfg.eval.goal_offset_steps,
    )
    if not tasks:
        log("Evaluation aborted: could not sample initial conditions.")
        return

    video_dir = Path(
        swm.data.utils.get_cache_dir(),
        "checkpoints",
        f"{cfg.run_name}",
        "videos",
        cfg.data.policy,
    )

    # 4. Rollout, one env-batch at a time
    start_time = time.time()
    batch_records: list[dict[str, np.ndarray]] = []
    videos_written = 0
    batch_times: list[float] = []

    for batch_idx in range(num_batches):
        batch_start = time.time()
        offset = batch_idx * num_envs
        batch_tasks = tasks[offset : offset + num_envs]
        n_real = len(batch_tasks)

        # The solver is configured for a fixed n_envs, so a short final batch is
        # padded with repeats and the padding is dropped from the results.
        if n_real < num_envs:
            padding = [batch_tasks[i % n_real] for i in range(num_envs - n_real)]
            batch_tasks = batch_tasks + padding

        video_budget = max(0, max_videos - videos_written)
        want_videos = video_budget > 0

        eta_str = ""
        if batch_times:
            mean_batch = sum(batch_times) / len(batch_times)
            eta_str = (
                f", ~{_fmt_duration(mean_batch * (num_batches - batch_idx))} remaining"
            )
        prefix = f"[batch {batch_idx + 1}/{num_batches}] "
        log(
            f"{prefix}episodes {offset + 1}-{offset + n_real} of {num_eval}"
            f"{'' if n_real == num_envs else f' ({num_envs - n_real} padded)'}"
            f"{eta_str}"
        )

        log(f"{prefix}loading goal/history frames...")
        initial_conditions = materialize_initial_conditions(
            cfg,
            dataset,
            batch_tasks,
            callable_cols,
            device,
            with_expert_pixels=want_videos,
        )

        initialize_simulation(world.envs, initial_conditions["states"])

        records, pixel_observations = perform_mpc_rollout(
            cfg,
            solver,
            world,
            initial_conditions,
            action_normalizer,
            camera_config,
            collect_pixels=want_videos,
            progress_prefix=prefix,
        )

        records = {k: v[:n_real] for k, v in records.items()}
        batch_records.append(records)

        if want_videos and pixel_observations is not None:
            n_videos = min(video_budget, n_real)
            log(f"{prefix}writing {n_videos} video(s) to {video_dir}")
            create_videos(
                pixel_observations[:n_videos],
                initial_conditions["expert_pixels"][:n_videos],
                initial_conditions["goal_pixels"][:n_videos],
                video_dir,
                successes=records["success"][:n_videos],
                start_index=videos_written,
            )
            videos_written += n_videos

        # Free the batch's GPU/CPU buffers before the next one allocates its own.
        del initial_conditions, pixel_observations
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        batch_times.append(time.time() - batch_start)
        running = aggregate_metrics(
            {
                k: np.concatenate([r[k] for r in batch_records])
                for k in batch_records[0]
            }
        )
        log(
            f"{prefix}done in {_fmt_duration(batch_times[-1])} — running "
            f"success rate {running['success_rate']:.3f} "
            f"({running['num_success']}/{running['num_evals']})"
        )

    eval_time = time.time() - start_time

    # 5. Aggregate and log
    all_records = {
        k: np.concatenate([r[k] for r in batch_records]) for k in batch_records[0]
    }
    metrics = aggregate_metrics(all_records)
    metrics["eval_time_seconds"] = eval_time
    log_results(cfg, metrics, eval_time, records=all_records)


@hydra.main(version_base=None, config_path="../config", config_name="lewm")
def main(cfg: DictConfig):
    run(cfg)


if __name__ == "__main__":
    main()


def load_jepa_model(cfg: DictConfig):
    ckpt_path = get_checkpoint_path(cfg)
    log(f"Loading checkpoint from: {ckpt_path}")

    jepa_model = initialize_world_model(cfg)

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

    lewm = spt.Module(
        model=jepa_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        config=cfg,
    )
    lewm.load_state_dict(state_dict, strict=True)

    jepa = lewm.model.to("cuda").eval()
    jepa.requires_grad_(False)
    return jepa
