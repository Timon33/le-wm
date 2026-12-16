#!/usr/bin/env python
"""Poster figure: cube-position probe correlation (r) vs. imagination horizon.

Reads the CSV produced by scripts/probe_imagination.py and renders the single
flagship panel used in the poster's "Probing under imagination" result: for each
encoder variant, Pearson r of the frozen cube-position probe applied to
autoregressively imagined latents, as a function of rollout step. Step 0 is the
encoded latent, so it equals the static-probe r in the results table.

    python scripts/plot_probe_imagination.py \
        --csv figures/probe_imagination.csv \
        --out figures/probe_imagination.pdf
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
TARGET = "cube_pos"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="figures/probe_imagination.csv")
    ap.add_argument("--out", default="figures/probe_imagination.pdf")
    ap.add_argument("--target", default=TARGET)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.grid": True, "grid.alpha": 0.35, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })

    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    for model, st in STYLE.items():
        s = df[(df.target == args.target) & (df.model == model)].sort_values("step")
        ax.plot(s.step, s.r, color=st["color"], marker=st["marker"], ms=6, lw=2.2,
                label=st["label"])

    steps = sorted(df.step.unique())
    ax.set_xticks(steps)
    ax.set_xlabel("Imagination step  (0 = encoded)")
    ax.set_ylabel("Cube-position $r$")
    ax.set_ylim(0.79, 0.915)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2,
              columnspacing=1.0, handletextpad=0.4)

    fig.tight_layout(pad=0.4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out} (+ .png)")


if __name__ == "__main__":
    main()
