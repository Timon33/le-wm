"""Estimate GPU memory vs. batch size for the LeWM training step.

Runs a real forward+backward of the training compute (encode -> predict ->
pred_loss + sigreg) at several batch sizes, records peak CUDA memory for each,
then fits a linear model `mem(B) ~= static + slope * B` and reports the largest
batch size that fits a memory budget. Use it to size a run *before* committing
GPU time.

Usage (needs a CUDA GPU + the dataset available, e.g. a small local sample):
    python scripts/mem_probe.py +task=train run_name=probe
    python scripts/mem_probe.py +task=train run_name=probe \
        --budget-gib 36 --sizes 2,4,8,16 --no-compile

Any extra `key=value` args are passed through to Hydra (the same overrides you
use with main.py). Probe-only flags start with `--`.
"""

import argparse
import os
import sys

import torch

# Allow running as `python scripts/mem_probe.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
from src.module import SIGReg
from src.train import initialize_world_model
from src.utils import get_data_loaders


def parse_args():
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--budget-gib", type=float, default=36.0,
                   help="Usable memory budget in GiB (leave headroom below the card's total).")
    p.add_argument("--sizes", type=str, default="1,2,4,8",
                   help="Comma-separated batch sizes to measure.")
    p.add_argument("--no-compile", action="store_true",
                   help="Skip torch.compile (compile changes the peak; match your real run).")
    # Everything else is a Hydra override.
    args, hydra_overrides = p.parse_known_args()
    return args, hydra_overrides


def build_forward(cfg, world_model, sigreg):
    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    def step(batch):
        batch["action"] = torch.nan_to_num(batch["action"], 0.0)
        out = world_model.encode(batch)
        emb = out["emb"]
        act_emb = out["act_emb"]
        ctx_emb, ctx_act = emb[:, :ctx_len], act_emb[:, :ctx_len]
        tgt_emb = emb[:, n_preds:]
        pred_emb = world_model.predict(ctx_emb, ctx_act)
        pred_loss = (pred_emb - tgt_emb).pow(2).mean()
        sig_loss = sigreg(emb.transpose(0, 1))
        return pred_loss + lambd * sig_loss

    return step


def main_probe():
    args, hydra_overrides = parse_args()
    if not torch.cuda.is_available():
        print("No CUDA device available; this probe measures GPU memory.")
        sys.exit(1)

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")

    sizes = sorted({int(s) for s in args.sizes.split(",") if s})
    max_bs = max(sizes)

    cfg = main.compose_config(hydra_overrides)
    # Load one CPU batch big enough to slice down to every probed size.
    cfg.loader.batch_size = max_bs
    cfg.loader.num_workers = 0
    train, _ = get_data_loaders(cfg)  # also populates cfg.wm dims
    full_batch = next(iter(train))

    world_model = initialize_world_model(cfg).to(device)
    if not args.no_compile:
        world_model = torch.compile(world_model)
    sigreg = SIGReg(**cfg.loss.sigreg.kwargs).to(device)
    opt = torch.optim.AdamW(world_model.parameters(), lr=1e-4)
    step = build_forward(cfg, world_model, sigreg)

    use_amp = str(cfg.trainer.get("precision", "")).startswith("bf16")
    T, V = cfg.wm.history_size + cfg.wm.num_preds, cfg.wm.get("num_views", 1)

    print(f"\nmodel params: {sum(p.numel() for p in world_model.parameters())/1e6:.1f}M | "
          f"T={T} views={V} img={cfg.img_size} precision={cfg.trainer.get('precision')} "
          f"compile={not args.no_compile}")
    print(f"effective images/step = B x T x V\n")
    print(f"{'batch':>6} {'eff.imgs':>9} {'peak GiB':>9}")

    results = []
    for b in sizes:
        sub = {k: (v[:b].to(device) if torch.is_tensor(v) else v)
               for k, v in full_batch.items()}
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = step(sub)
            loss.backward()
            opt.step()
            peak = torch.cuda.max_memory_allocated() / 1024**3
            results.append((b, peak))
            print(f"{b:>6} {b*T*V:>9} {peak:>9.2f}")
        except torch.OutOfMemoryError:
            print(f"{b:>6} {b*T*V:>9} {'OOM':>9}")
            break

    if len(results) >= 2:
        # Linear fit mem = static + slope * B (least squares on the two ends is
        # enough; activations scale ~linearly with batch).
        (b0, m0), (b1, m1) = results[0], results[-1]
        slope = (m1 - m0) / (b1 - b0)
        static = m0 - slope * b0
        max_fit = int((args.budget_gib - static) / slope) if slope > 0 else -1
        print(f"\nfit: mem(B) ~= {static:.2f} + {slope:.3f} * B  (GiB)")
        print(f"static (weights+optim+overhead): {static:.2f} GiB")
        print(f"per-sample activations:          {slope*1024:.0f} MiB/sample")
        print(f"=> largest batch under {args.budget_gib:.0f} GiB budget: ~{max_fit}")
        print("   (verify the recommendation with one more probe at that size)")


if __name__ == "__main__":
    main_probe()
