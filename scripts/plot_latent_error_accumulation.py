#!/usr/bin/env python
"""Poster figure: relative latent-error accumulation vs. imagination horizon.

Reads the CSV produced by scripts/latent_error_accumulation.py and renders the
companion panel to the probing-under-imagination plot: for each encoder
variant, the rollout MSE between imagined and encoded latents, normalized so
the first prediction's error is 1. Raw latent MSE is not comparable across
JEPA variants (each has its own latent scale); the normalized curves compare
how fast error *accumulates*.

    python scripts/plot_latent_error_accumulation.py \
        --csv figures/latent_error_accumulation.csv \
        --out figures/latent_error_accumulation.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Poster palette: tumdark / tumblue / accent / tumgreen.
TUMDARK, TUMBLUE, ACCENT, TUMGREEN = "#003359", "#0065BD", "#E37222", "#A2AD00"
STYLE = {
    "baseline": dict(color=TUMDARK, marker="o", label="Baseline"),
    "cls-bn": dict(color=TUMGREEN, marker="D", label="CLS-BN"),
    "cvc": dict(color=TUMBLUE, marker="s", label="CVC"),
    "cv": dict(color=ACCENT, marker="^", label="CV"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="figures/latent_error_accumulation.csv")
    ap.add_argument("--out", default="figures/latent_error_accumulation.pdf")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df.step >= 1]  # step 0 is the encoded latent (error 0 by construction)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.grid": True, "grid.alpha": 0.35, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })

    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    for model, st in STYLE.items():
        s = df[df.model == model].sort_values("step")
        ax.plot(s.step, s.rel_mse, color=st["color"], marker=st["marker"], ms=6,
                lw=2.2, label=st["label"])

    steps = sorted(df.step.unique())
    ax.set_xticks(steps if len(steps) <= 8 else steps[::len(steps) // 8 + 1])
    ax.set_xlabel("Imagination step")
    ax.set_ylabel("Relative MSE")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)

    fig.tight_layout(pad=0.4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out} (+ .png)")


if __name__ == "__main__":
    main()
