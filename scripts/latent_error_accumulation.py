#!/usr/bin/env python
"""Relative latent-error accumulation: normalized rollout MSE vs. horizon.

The training-time ``latent_rollout/relative_latent_mse_step_{t}`` metric
(src/latent_probe.py) tracks the raw MSE between imagined and encoded latents.
Raw latent MSE is not comparable across JEPA variants: each model has its own
latent space with its own scale. This script normalizes each model's rollout
curve by its *first prediction* error, so step 1 is defined to be 1 and later
steps read as "x times the one-step error" -- the growth rate of the curve is
then comparable across models.

Pipeline, per checkpoint (same loading path as scripts/probe_imagination.py):
  1. Load the checkpoint's own ``config.yaml`` and rebuild the JEPA via
     ``initialize_world_model`` + ``lewm_weights.ckpt``.
  2. Autoregressively imagine ``goal_offset_steps // frameskip`` steps on the
     long-horizon val loader (as ``LatentProbeCallback._evaluate_imagination``).
  3. Per step t: mse_t = MSE(imagined latent, encoded ground-truth latent),
     rel_mse_t = mse_t / mse_1.

Output CSV columns: model, step, mse, rel_mse. Step 0 is the last observed
latent (mse 0); the anchor is step 1 (rel_mse 1). For the poster, plot
rel_mse vs step from step 1 with pgfplots.

Usage (needs a trained checkpoint and the dataset):

    python scripts/latent_error_accumulation.py \
        --ckpt baseline=/path/to/checkpoints/<baseline_run> \
        --ckpt cvc=/path/to/checkpoints/<cvc_run> \
        --ckpt cv=/path/to/checkpoints/<cv_run> \
        --out figures/latent_error_accumulation.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_imagination import collect, load_model  # noqa: E402

log = logging.getLogger("latent_error_accumulation")


@torch.no_grad()
def rollout_latent_mse(cfg, model, latents, actions, horizon):
    """Autoregressive latent rollout; per-step MSE against encoded latents.

    Mirrors LatentProbeCallback._evaluate_imagination's rollout loop, but only
    scores the latent error itself (no probes). Returns list of raw MSE floats,
    index = rollout step (step 0 is the last observed latent, so mse 0).
    """
    history = cfg.wm.history_size

    model.eval()
    predicted = latents[:, history - 1: history]  # last *observed* latent
    emb = latents[:, :history]
    act = actions[:, :history]

    for t in tqdm(range(horizon), desc="  rollout", unit="step"):
        act_emb = model.action_encoder(act)
        pred = model.predict(emb[:, -history:], act_emb[:, -history:])[:, -1:]
        emb = torch.cat([emb, pred], dim=1)
        predicted = torch.cat([predicted, pred], dim=1)
        if history + t < actions.size(1):
            nxt = actions[:, history + t: history + t + 1]
        else:
            nxt = torch.zeros_like(act[:, -1:])
        act = torch.cat([act, nxt], dim=1)

    eval_horizon = min(horizon + 1, latents.size(1) - history + 1)

    mses = []
    for t in range(eval_horizon):
        true_t = latents[:, history - 1 + t]
        mses.append(F.mse_loss(predicted[:, t], true_t).item())
    return mses


def run_checkpoint(label, ckpt_dir, device, max_val_batches, horizon_override):
    log.info("=== %s: %s ===", label, ckpt_dir)

    t0 = time.monotonic()
    log.info("loading config + weights, building dataloaders ...")
    cfg, model, train_loader, _ = load_model(Path(ckpt_dir), device)
    log.info("model ready in %.1fs", time.monotonic() - t0)

    frameskip = cfg.data.dataset.frameskip
    horizon = horizon_override or cfg.eval.goal_offset_steps // frameskip
    log.info("dataset=%s horizon=%d", cfg.data.dataset.name, horizon)

    # Long-horizon loader: history + horizon frames per clip (as the callback builds).
    num_steps = cfg.wm.history_size + horizon
    train_ds = train_loader.dataset
    base_dataset = getattr(train_ds, "dataset", train_ds)
    from src.utils import get_probe_val_loader
    long_loader = get_probe_val_loader(cfg, num_steps, base_dataset=base_dataset)

    # collect() stops after max_val_batches batches, so cap the bar there.
    n_batches = max_val_batches
    try:
        n_batches = min(n_batches, len(long_loader))
    except TypeError:
        pass
    t0 = time.monotonic()
    L, _, A = collect(
        model,
        tqdm(long_loader, total=n_batches, desc="  encoding", unit="batch"),
        max_val_batches * cfg.loader.batch_size,
        device,
        keep_time=True,
    )
    log.info("encoded %d clips x %d steps in %.1fs",
             L.shape[0], L.shape[1], time.monotonic() - t0)

    t0 = time.monotonic()
    mses = rollout_latent_mse(cfg, model, L, A, horizon)
    log.info("rollout done in %.1fs", time.monotonic() - t0)
    if len(mses) < 2 or mses[1] <= 0:
        raise RuntimeError(f"{label}: no valid first-prediction error to normalize by")

    rows = [
        {"model": label, "step": t, "mse": m, "rel_mse": m / mses[1]}
        for t, m in enumerate(mses)
    ]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", action="append", required=True, metavar="LABEL=DIR",
                    help="Checkpoint dir (with config.yaml + lewm_weights.ckpt). Repeatable.")
    ap.add_argument("--out", default="figures/latent_error_accumulation.csv")
    ap.add_argument("--max-val-batches", type=int, default=50)
    ap.add_argument("--horizon", type=int, default=None,
                    help="Rollout steps; default is goal_offset_steps // frameskip from each config.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    log.info("device=%s, %d model(s) to evaluate", device, len(args.ckpt))

    t_start = time.monotonic()
    all_rows = []
    for i, spec in enumerate(args.ckpt, 1):
        label, _, path = spec.partition("=")
        log.info("[model %d/%d] %s", i, len(args.ckpt), label)
        all_rows += run_checkpoint(label, path, device, args.max_val_batches,
                                   args.horizon)

    df = pd.DataFrame(all_rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("wrote %d rows -> %s (total %.1fs)",
             len(df), out, time.monotonic() - t_start)

    piv = df.pivot(index="step", columns="model", values="rel_mse")
    print("\nrel_mse vs rollout step (step 1 = 1):")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
