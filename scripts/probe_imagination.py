#!/usr/bin/env python
"""Imagination-probe eval: linear-probe correlation (r) vs. rollout horizon.

For each checkpoint, this reproduces the offline half of
``LatentProbeCallback._evaluate_imagination`` (src/latent_probe.py) but records
the full metric triple (MSE / R^2 / **Pearson r**) at every rollout step instead
of only MSE. It is eval-only -- no training -- and writes a tidy CSV with one row
per (model, target, step) plus per-step means over a "legible" target subset.

Pipeline, per checkpoint:
  1. Load the checkpoint's own ``config.yaml`` (dataset, num_views, encoder type),
     so single-view baseline and multi-view variants each build correctly.
  2. Rebuild the JEPA via ``initialize_world_model`` and load weights from
     ``lewm_weights.ckpt`` (Lightning state_dict, ``model._orig_mod.`` prefix).
  3. Fit closed-form OLS probes on train latents (as the callback does).
  4. Autoregressively imagine ``goal_offset_steps // frameskip`` steps on the
     long-horizon val loader, applying the frozen probes at each step.
  5. Record mse / r2 / pearson per target per step.

Pearson r is the axis of interest: it is scale-free, so it is comparable across
variants even though the single-view baseline is scored on a different dataset.
At step 0 the imagination r equals the static-probe r logged during training.

Usage (needs a trained checkpoint and the dataset):

    python scripts/probe_imagination.py \
        --ckpt baseline=/path/to/checkpoints/<baseline_run> \
        --ckpt cvc=/path/to/checkpoints/<cvc_run> \
        --ckpt cv=/path/to/checkpoints/<cv_run> \
        --out figures/probe_imagination.csv

Add ``cls-bn`` once that run exists. ``--ckpt`` is repeatable; LABEL is the name
used in the poster ("baseline", "cvc", "cv", "cls-bn").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

# Allow running as `python scripts/probe_imagination.py` from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Same import shims the training entrypoint / probe notebook use so that
# `initialize_world_model` and the pickled modules resolve cleanly.
import src.jepa as jepa
import src.module as module

sys.modules["jepa"] = jepa
sys.modules["module"] = module

from src.train import initialize_world_model  # noqa: E402
from src.utils import get_data_loaders, get_probe_val_loader  # noqa: E402
from src.latent_probe import OBS_SLICES, _compute_metrics  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

# Targets whose per-step r is averaged into the "mean" curve. These mirror the
# static probe table on the poster (the legible ones); cube_quat / *_yaw stay
# near-unlearnable (r~0) across all variants and only add noise to a mean.
MEAN_SUBSET = ("joint_pos", "effector_pos", "gripper", "cube_pos")


def load_model(ckpt_dir: Path, device):
    """Rebuild the JEPA from a checkpoint dir's config + Lightning weights."""
    cfg = OmegaConf.load(ckpt_dir / "config.yaml")

    # get_data_loaders back-fills cfg.wm.{num_views,num_channels,action_dim,...}
    # which initialize_world_model needs; it must run before building the model.
    train_loader, val_loader = get_data_loaders(cfg)

    model = initialize_world_model(cfg).to(device).eval()

    ckpt = torch.load(ckpt_dir / "lewm_weights.ckpt", map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    prefix = "model._orig_mod."
    state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [warn] {len(missing)} missing keys (e.g. {missing[:3]})")
    if unexpected:
        print(f"  [warn] {len(unexpected)} unexpected keys (e.g. {unexpected[:3]})")

    for p in model.parameters():
        p.requires_grad_(False)

    return cfg, model, train_loader, val_loader


@torch.no_grad()
def collect(model, loader, max_frames, device, target_key="observation", keep_time=False):
    """Encode batches until `max_frames` frames gathered.

    keep_time=False -> flat (N, D) latents / (N, obs) targets (for probe fitting).
    keep_time=True  -> (B, T, D) latents, (B, T, obs) targets, (B, T, A) actions
                       (for the autoregressive rollout).
    """
    model.eval()
    lat, tgt, act = [], [], []
    n = 0
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        if "action" in batch:
            batch["action"] = torch.nan_to_num(batch["action"], 0.0)
        emb = model.encode(batch)["emb"]  # (B, T, D)
        lat.append(emb.cpu())
        tgt.append(batch[target_key].cpu())
        if "action" in batch:
            act.append(batch["action"].cpu())
        n += emb.shape[0] * (1 if keep_time else emb.shape[1])
        if n >= max_frames:
            break

    if keep_time:
        L = torch.cat(lat, 0)
        T = torch.cat(tgt, 0)
        A = torch.cat(act, 0) if act else None
        return L.to(device), T.to(device), (A.to(device) if A is not None else None)

    X = torch.cat([e.reshape(-1, e.size(-1)) for e in lat])[:max_frames]
    Y = torch.cat([t.reshape(-1, t.size(-1)) for t in tgt])[:max_frames]
    return X, Y


def fit_probes(Xtr, Ytr, targets):
    """One closed-form OLS probe per target group."""
    X = Xtr.detach().cpu().numpy().astype(np.float64)
    probes = {}
    for name, key in targets.items():
        s, e = OBS_SLICES[key]
        probes[name] = LinearRegression().fit(X, Ytr[:, s:e].detach().cpu().numpy().astype(np.float64))
    return probes


@torch.no_grad()
def imagine_and_score(cfg, model, probes, latents, full_targets, actions, device):
    """Autoregressive latent rollout + per-step probe metrics.

    Mirrors LatentProbeCallback._evaluate_imagination but scores mse/r2/pearson.
    Returns list of dict rows: {target, step, mse, r2, r}.
    """
    history = cfg.wm.history_size
    frameskip = cfg.data.dataset.frameskip
    horizon = cfg.eval.goal_offset_steps // frameskip

    model.eval()
    predicted = latents[:, history - 1: history]  # last *observed* latent
    emb = latents[:, :history]
    act = actions[:, :history]

    for t in range(horizon):
        act_emb = model.action_encoder(act)
        pred = model.predict(emb[:, -history:], act_emb[:, -history:])[:, -1:]
        emb = torch.cat([emb, pred], dim=1)
        predicted = torch.cat([predicted, pred], dim=1)
        if history + t < actions.size(1):
            nxt = actions[:, history + t: history + t + 1]
        else:
            nxt = torch.zeros_like(act[:, -1:])
        act = torch.cat([act, nxt], dim=1)

    eval_horizon = min(horizon + 1, full_targets.size(1) - history + 1)

    rows = []
    for t in range(eval_horizon):
        latents_t = predicted[:, t]
        for name, probe in probes.items():
            s, e = OBS_SLICES[cfg.eval.probe.targets[name]]
            target_t = full_targets[:, history - 1 + t, s:e].cpu().numpy().astype(np.float64)
            pred_t = probe.predict(latents_t.detach().cpu().numpy().astype(np.float64))
            m = _compute_metrics(pred_t, target_t)
            rows.append({"target": name, "step": t, "mse": m["mse"], "r2": m["r2"], "r": m["pearson"]})
    return rows


def canonical_targets():
    """Probe target set from the *current* repo config, so every variant is
    scored on the same targets regardless of what its saved config happened to
    list. Observation layout (OBS_SLICES) is shared across datasets."""
    import main
    cfg = main.compose_config(["+task=train", "run_name=probe_imag"])
    return cfg.eval.probe.targets


def run_checkpoint(label, ckpt_dir, device, n_train, max_val_batches, targets):
    print(f"\n=== {label}: {ckpt_dir} ===")
    cfg, model, train_loader, val_loader = load_model(Path(ckpt_dir), device)
    # Score the canonical target set (not the checkpoint's saved list).
    cfg.eval.probe.targets = targets
    enc_type = OmegaConf.select(cfg, "wm.encoder.type", default="cross_view")
    print(f"  encoder={enc_type} num_views={cfg.wm.get('num_views', 1)} "
          f"dataset={cfg.data.dataset.name}")

    Xtr, Ytr = collect(model, train_loader, n_train, device)
    print(f"  fit probes on {Xtr.shape[0]} train frames")
    probes = fit_probes(Xtr, Ytr, targets)

    # Long-horizon loader: history + horizon frames per clip (as the callback builds).
    frameskip = cfg.data.dataset.frameskip
    num_steps = cfg.wm.history_size + cfg.eval.goal_offset_steps // frameskip
    # train_loader.dataset is the Subset, matching trainer.datamodule.train.dataset
    # in the callback; its .dataset is the underlying transformed dataset.
    train_ds = train_loader.dataset
    base_dataset = getattr(train_ds, "dataset", train_ds)
    long_loader = get_probe_val_loader(cfg, num_steps, base_dataset=base_dataset)

    L, T, A = collect(model, long_loader, max_val_batches * cfg.loader.batch_size,
                      device, keep_time=True)
    print(f"  rollout on {L.shape[0]} clips x {L.shape[1]} steps")
    rows = imagine_and_score(cfg, model, probes, L, T, A, device)
    for r in rows:
        r["model"] = label
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, metavar="LABEL=DIR",
                    help="Checkpoint dir (with config.yaml + lewm_weights.ckpt). Repeatable.")
    ap.add_argument("--out", default="figures/probe_imagination.csv")
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--max-val-batches", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)

    targets = canonical_targets()
    print(f"scoring {len(targets)} targets: {list(targets)}")

    all_rows = []
    for spec in args.ckpt:
        label, _, path = spec.partition("=")
        all_rows += run_checkpoint(label, path, device, args.n_train,
                                   args.max_val_batches, targets)

    df = pd.DataFrame(all_rows)

    # Per-step mean r over the legible subset, one synthetic "mean" target per model.
    sub = df[df.target.isin(MEAN_SUBSET)]
    mean_df = (sub.groupby(["model", "step"], as_index=False)[["mse", "r2", "r"]].mean())
    mean_df["target"] = "mean"
    df = pd.concat([df, mean_df], ignore_index=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nwrote {len(df)} rows -> {out}")

    # Quick console summary: r at step 0 and last step, mean target.
    piv = df[df.target == "mean"].pivot(index="step", columns="model", values="r")
    print("\nmean-r vs rollout step:")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
