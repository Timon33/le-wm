"""Diagnose how many evaluation episodes are trivially solved at t=0.

The eval protocol sets the cube target to ``privileged_block_0_pos`` at
``t_start + goal_offset_steps`` (see ``eval.callables`` in ``config/lewm.yaml``)
and OGBench's cube env fires success whenever the block sits within 4cm of that
target (``ogbench/manipspace/envs/cube_env.py:_compute_successes``). In expert
``cube_single`` demonstrations the block is stationary for most of the episode --
the arm spends the bulk of it reaching, descending and grasping -- so a start
time sampled outside the short carry phase yields ``target ~= current block pos``
and the episode is already solved before the planner acts.

This script quantifies that floor. It never touches a checkpoint, a simulator or
a GPU: it only reads the dataset columns and (optionally) an existing
``evaluation_results.txt``.

Two modes, both can run together:

``--mode dataset`` (default)
    Replays the exact sampling used by ``src.eval.build_eval_tasks`` and also
    sweeps every admissible ``(episode, t_start)`` pair for a low-variance
    population estimate. Reports the fraction of tasks whose goal displacement
    falls inside the success tolerance, plus how many tasks survive a range of
    candidate filter thresholds.

``--mode results``
    Parses the ``==== PER-EPISODE ====`` table that ``src.eval.log_results``
    appends and reports ``frac(success_step == 1)`` -- episodes that succeeded on
    the very first env step -- alongside the success rate restricted to the
    non-trivial complement.

Examples::

    # dataset-side floor for the default eval config
    python scripts/eval_task_diagnostics.py

    # sweep the goal offset to find one that actually moves the block
    python scripts/eval_task_diagnostics.py --goal-offsets 25 50 75 100

    # re-read an eval that already ran
    python scripts/eval_task_diagnostics.py --mode results \\
        --results ~/.stable-wm/checkpoints/<run>/results/<policy>/evaluation_results.txt
"""

import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# OGBench declares success at ||obj_pos - target_pos|| <= 0.04 for the cube
# tasks. Position only; the target quaternion is set but never checked.
CUBE_SUCCESS_TOL = 0.04

# Candidate cutoffs for a "goal displacement" filter on task sampling, as
# multiples of the success tolerance. 1x only removes the guaranteed-success
# tasks; larger margins also drop the ones a random flail can stumble into.
FILTER_MARGINS = (1.0, 1.5, 2.0, 3.0, 5.0)


# --------------------------------------------------------------------------
# dataset-side diagnosis
# --------------------------------------------------------------------------


def _load_dataset(overrides):
    """Compose the Hydra config and build the same val dataset eval uses."""
    import main
    from src.utils import get_val_dataset

    cfg = main.compose_config(["+task=eval", *overrides])
    dataset, val_indices = get_val_dataset(cfg)
    return cfg, dataset, val_indices


def _val_episode_ids(dataset, val_indices):
    """Mirror ``src.eval.setup_dataset_and_stats`` episode bookkeeping."""
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    ep_offsets = dataset.offsets
    all_ep_idx = np.asarray(dataset.get_col_data(col_name))
    episode_id_map = all_ep_idx[ep_offsets]
    id_to_rank = {ep_id: rank for rank, ep_id in enumerate(episode_id_map)}

    val_ep_ranks = [dataset.clip_indices[i][0] for i in val_indices]
    ep_indices = np.unique(episode_id_map[val_ep_ranks])

    return col_name, ep_indices, id_to_rank


def _block_positions(dataset, column):
    """Fetch the privileged block-position column, or explain what exists."""
    try:
        pos = np.asarray(dataset.get_col_data(column))
    except (KeyError, ValueError) as exc:
        available = [c for c in dataset.column_names if "block" in c or "pos" in c]
        raise SystemExit(
            f"Could not read column '{column}': {exc}\n"
            f"Candidate columns in this dataset: {available}\n"
            f"Pass the right one with --block-pos-column."
        ) from exc

    if pos.ndim == 1:
        raise SystemExit(
            f"Column '{column}' is 1-D (shape {pos.shape}); expected (T, 3) "
            f"cartesian positions."
        )
    # Some datasets carry a full 7-dof pose; success only uses xyz.
    return pos[:, :3].astype(np.float64)


def sampled_displacements(cfg, dataset, ep_indices, col_name, id_to_rank,
                          block_pos, goal_offset, num_eval):
    """Goal displacement for the exact tasks ``build_eval_tasks`` would draw.

    Reuses eval's own sampler rather than reimplementing it, so the numbers
    reported here are the numbers the next eval run will see (same ``cfg.seed``).
    """
    from src.eval import build_eval_tasks

    tasks = build_eval_tasks(
        cfg, dataset, ep_indices, col_name, id_to_rank, num_eval, goal_offset
    )
    if not tasks:
        return np.empty(0), []

    d = np.array([
        np.linalg.norm(block_pos[t.t_goal_abs] - block_pos[t.t_start_abs])
        for t in tasks
    ])
    return d, tasks


def population_displacements(dataset, ep_indices, col_name, block_pos,
                             history_size, frameskip, goal_offset):
    """Goal displacement for *every* admissible (episode, t_start) pair.

    ``build_eval_tasks`` draws ``num_eval`` samples from this population, so the
    population statistic is the same quantity measured without sampling noise.
    """
    from src.eval import _get_valid_episode_ids, _index_episodes

    valid_ep_ids, ep_idx_data = _get_valid_episode_ids(
        dataset, ep_indices, col_name, history_size, frameskip, goal_offset
    )
    if not valid_ep_ids:
        return np.empty(0), 0

    ep_positions = _index_episodes(ep_idx_data, valid_ep_ids)
    min_start = (history_size - 1) * frameskip

    chunks = []
    for ep_id in valid_ep_ids:
        rows = ep_positions[int(ep_id)]
        ep_len = len(rows)
        max_start = ep_len - goal_offset - 1
        if max_start <= min_start:
            continue

        # Matches build_eval_tasks: t_start in [min_start, max_start), goal
        # clamped to the last frame of the episode.
        starts_rel = np.arange(min_start, max_start)
        goals_rel = np.minimum(ep_len - 1, starts_rel + goal_offset)

        start_abs = rows[starts_rel]
        goal_abs = rows[goals_rel]
        chunks.append(
            np.linalg.norm(block_pos[goal_abs] - block_pos[start_abs], axis=-1)
        )

    if not chunks:
        return np.empty(0), len(valid_ep_ids)
    return np.concatenate(chunks), len(valid_ep_ids)


def summarize(label, d, tol):
    """Print the trivial-task floor and the survival curve for a filter."""
    n = d.size
    if n == 0:
        print(f"\n{label}: no admissible tasks")
        return

    trivial = int((d <= tol).sum())
    print(f"\n{label}  (n = {n})")
    print(f"  already at goal at t=0 (d <= {tol:.3f} m): "
          f"{trivial}/{n} = {trivial / n:.3f}")
    print("  -> any policy, including random, scores these as successes.")

    qs = [0, 10, 25, 50, 75, 90, 100]
    vals = np.percentile(d, qs)
    print("  goal displacement percentiles (m): "
          + "  ".join(f"p{q}={v:.4f}" for q, v in zip(qs, vals)))

    print("  survival under a displacement filter:")
    for m in FILTER_MARGINS:
        thr = m * tol
        keep = int((d > thr).sum())
        print(f"    d > {m:>3.1f}x tol ({thr:.3f} m): "
              f"{keep}/{n} = {keep / n:.3f} kept")


def run_dataset_mode(args):
    cfg, dataset, val_indices = _load_dataset(args.overrides)
    col_name, ep_indices, id_to_rank = _val_episode_ids(dataset, val_indices)
    block_pos = _block_positions(dataset, args.block_pos_column)

    history_size = cfg.wm.history_size
    frameskip = cfg.data.dataset.frameskip
    num_eval = args.num_eval or int(cfg.eval.num_eval)
    offsets = args.goal_offsets or [int(cfg.eval.goal_offset_steps)]

    print("=" * 72)
    print("DATASET-SIDE EVAL DIAGNOSTIC")
    print("=" * 72)
    print(f"dataset          : {cfg.data.dataset.name}")
    print(f"val episodes     : {len(ep_indices)}")
    print(f"history_size     : {history_size}   frameskip: {frameskip}")
    print(f"success tolerance: {args.tol:.3f} m (ogbench cube_env)")
    print(f"num_eval         : {num_eval}   seed: {cfg.seed}")

    for goal_offset in offsets:
        print("\n" + "-" * 72)
        print(f"goal_offset_steps = {goal_offset} env steps "
              f"(= {goal_offset / frameskip:.1f} latent steps)")
        print("-" * 72)

        pop_d, n_eps = population_displacements(
            dataset, ep_indices, col_name, block_pos,
            history_size, frameskip, goal_offset,
        )
        summarize(f"population over {n_eps} valid episodes", pop_d, args.tol)

        samp_d, _ = sampled_displacements(
            cfg, dataset, ep_indices, col_name, id_to_rank,
            block_pos, goal_offset, num_eval,
        )
        summarize(f"as sampled by build_eval_tasks (seed={cfg.seed})",
                  samp_d, args.tol)

        if args.csv:
            out = Path(args.csv).with_suffix("")
            path = Path(f"{out}_offset{goal_offset}.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(path, pop_d, delimiter=",", header="goal_displacement_m",
                       comments="")
            print(f"\n  wrote population displacements to {path}")


# --------------------------------------------------------------------------
# results-file diagnosis
# --------------------------------------------------------------------------

_PER_EPISODE_HEADER = "==== PER-EPISODE ===="
_ROW = re.compile(r"^(\d+)\t(\d+)\t(-?\d+)\t(-?\d+)\s*$")


def parse_per_episode_blocks(path):
    """Extract every ``==== PER-EPISODE ====`` table from a results file.

    ``log_results`` opens the file in append mode, so one file usually holds
    several runs. Returns a list of (success, episode_steps, success_step)
    arrays, oldest first.
    """
    text = Path(path).read_text()
    blocks = []
    for chunk in text.split(_PER_EPISODE_HEADER)[1:]:
        rows = []
        for line in chunk.splitlines():
            if line.startswith("idx\t"):
                continue
            m = _ROW.match(line)
            if m is None:
                if rows:
                    break  # table ended; the rest is the next run's config
                continue
            rows.append([int(g) for g in m.groups()[1:]])
        if rows:
            arr = np.array(rows, dtype=np.int64)
            blocks.append((arr[:, 0].astype(bool), arr[:, 1], arr[:, 2]))
    return blocks


def report_block(label, success, episode_steps, success_step):
    n = success.size
    # success_step is the env step at which success first fired (-1 = never).
    # A value of 1 means the very first stepped frame was already at goal.
    trivial = (success_step == 1)
    n_trivial = int(trivial.sum())

    rate = float(success.mean())
    stderr = float(np.sqrt(rate * (1 - rate) / n)) if n else float("nan")

    print(f"\n{label}  (n = {n})")
    print(f"  reported success rate : {rate:.3f} +/- {stderr:.3f}")
    print(f"  succeeded on step 1   : {n_trivial}/{n} = {n_trivial / n:.3f}")

    nt = ~trivial
    n_nt = int(nt.sum())
    if n_nt == 0:
        print("  every episode was already solved at t=0 -- "
              "this eval measures nothing.")
        return

    nt_rate = float(success[nt].mean())
    nt_stderr = float(np.sqrt(nt_rate * (1 - nt_rate) / n_nt))
    print(f"  non-trivial subset    : {n_nt} episodes, "
          f"success {nt_rate:.3f} +/- {nt_stderr:.3f}")

    solved = success_step[success & nt]
    if solved.size:
        print(f"  steps to success (non-trivial): "
              f"median {np.median(solved):.0f}, mean {solved.mean():.1f}")

    # n needed to resolve a 10-point gap at 95% confidence, given this rate.
    if 0 < nt_rate < 1:
        needed = int(np.ceil(2 * (1.96 ** 2) * nt_rate * (1 - nt_rate) / (0.10 ** 2)))
        print(f"  episodes needed to resolve a 10-pt gap at 95%: ~{needed}")


def run_results_mode(args):
    print("=" * 72)
    print("RESULTS-FILE EVAL DIAGNOSTIC")
    print("=" * 72)

    for path in args.results:
        blocks = parse_per_episode_blocks(path)
        print(f"\n{path}")
        if not blocks:
            print("  no PER-EPISODE table found "
                  "(older runs did not write one -- re-run the eval)")
            continue

        chosen = blocks if args.all_runs else blocks[-1:]
        offset = len(blocks) - len(chosen)
        for i, (success, steps, sstep) in enumerate(chosen):
            report_block(f"  run {offset + i + 1}/{len(blocks)}",
                         success, steps, sstep)


# --------------------------------------------------------------------------


def main_cli():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", choices=["dataset", "results", "both"],
                   default="dataset")
    p.add_argument("--results", nargs="*", default=[],
                   help="paths to evaluation_results.txt files")
    p.add_argument("--all-runs", action="store_true",
                   help="report every appended run, not just the last")
    p.add_argument("--goal-offsets", nargs="*", type=int, default=None,
                   help="override eval.goal_offset_steps; accepts several to sweep")
    p.add_argument("--num-eval", type=int, default=None,
                   help="override eval.num_eval for the sampled estimate")
    p.add_argument("--tol", type=float, default=CUBE_SUCCESS_TOL,
                   help="success tolerance in metres")
    p.add_argument("--block-pos-column", default="privileged_block_0_pos",
                   help="dataset column holding the cube position")
    p.add_argument("--csv", default=None,
                   help="write population displacements to this csv stem")
    p.add_argument("overrides", nargs="*", default=[],
                   help="extra Hydra overrides, e.g. data.policy=random")
    args = p.parse_args()

    if args.mode in ("results", "both"):
        if not args.results:
            p.error("--mode results requires --results <path> ...")
        run_results_mode(args)

    if args.mode in ("dataset", "both"):
        run_dataset_mode(args)


if __name__ == "__main__":
    main_cli()
