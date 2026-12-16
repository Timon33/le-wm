#!/usr/bin/env python
"""Encoder attention maps: camera tokens -> patch tokens, last encoder layer.

Renders a V x V grid (default 4x4): one **row per camera token**, one **column
per view**, each cell being that view's RGB frame overlaid with the attention
mass camera token *i* places on view *j*'s patches.

Why the composition matters (``cross_view_camera``)
---------------------------------------------------
``CrossViewCameraViT`` runs two stages per block:

  1. frame stage  -- within-view self-attention; cam token *v* attends to the
     patches of view *v* **only**;
  2. global stage -- cross-view exchange restricted to the V camera tokens.

So the *direct* cam->patch attention of the last layer is block-diagonal: cam
token *i* never queries view *j*'s patches (i != j). The informative 4x4 map is
the composition of the last block's two stages, which is what the final camera
token actually reads:

    M[i, view j patches] = G[i, j] * A_frame[j][cam -> patches]

with G the last block's global (cam<->cam) attention. Rows sum to 1, so cell
mass is directly comparable across the row. This is ``--mode last`` (default).

Other modes:
  ``frame``   -- last block's frame stage only. Diagonal by construction; the
                 off-diagonal cells are empty. Useful as a sanity check.
  ``rollout`` -- attention rollout (Abnar & Zuidema 2020) over *all* blocks and
                 both stages, with residual mixing ``0.5*(A + I)`` re-normalized.
                 Accounts for information that entered cam_i via earlier layers.

``cross_view`` checkpoints are also supported: there the global stage attends
over all V*(1+P) tokens, so the same composition works unchanged.

Usage (needs a trained checkpoint and the dataset):

    python scripts/encoder_attention_maps.py \
        --ckpt /path/to/checkpoints/<cvc_run> \
        --out figures/encoder_attention.png \
        --samples 0 1 2 --mode last

Writes one figure per sample: ``<out_stem>_s<idx>_t<time>.<ext>``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_imagination import load_model  # noqa: E402  (import shims live there)

from src.multiview_encoder import CrossViewCameraViT, CrossViewViT  # noqa: E402
from src.utils import denormalize_imagenet  # noqa: E402
from src.vision_transformer import ViTSelfAttention  # noqa: E402

log = logging.getLogger("encoder_attention_maps")


# ════════════════════════════════════════════════════════════════════════════
# Attention capture
# ════════════════════════════════════════════════════════════════════════════


class AttentionRecorder:
    """Capture softmax attention probabilities from every ``ViTSelfAttention``.

    ``ViTSelfAttention`` calls ``F.scaled_dot_product_attention``, which fuses
    the softmax and never materializes the probabilities. We hook the module
    input and recompute ``softmax(Q K^T * scale)`` from the module's own
    projections -- identical math, just the intermediate the fused kernel drops.

    Probabilities are stored head-reduced, keyed by ``id(module)``.
    """

    def __init__(self, head_reduce: str = "mean"):
        if head_reduce not in ("mean", "max"):
            raise ValueError(f"head_reduce must be 'mean' or 'max', got {head_reduce}")
        self.head_reduce = head_reduce
        self.probs: dict[int, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def attach(self, root: torch.nn.Module) -> "AttentionRecorder":
        for module in root.modules():
            if isinstance(module, ViTSelfAttention):
                self._handles.append(
                    module.register_forward_pre_hook(self._hook, with_kwargs=True)
                )
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()

    def _hook(self, module: ViTSelfAttention, args, kwargs):
        hidden_states = kwargs.get("hidden_states", args[0] if args else None)
        attn_mask = kwargs.get("attn_mask", args[1] if len(args) > 1 else None)

        b = hidden_states.shape[0]
        shape = (b, -1, module.num_attention_heads, module.attention_head_size)
        query = module.query(hidden_states).view(*shape).transpose(1, 2)
        key = module.key(hidden_states).view(*shape).transpose(1, 2)

        scores = (query.float() @ key.float().transpose(-1, -2)) * module.scaling
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask

        probs = scores.softmax(dim=-1)  # (B, H, N, N)
        if self.head_reduce == "mean":
            probs = probs.mean(dim=1)
        else:
            probs = probs.amax(dim=1)
        self.probs[id(module)] = probs.detach().cpu()


# ════════════════════════════════════════════════════════════════════════════
# Per-block attention matrices in the flat (V*T, V*T) token space
# ════════════════════════════════════════════════════════════════════════════
#
# Flat index convention: view v, token t  ->  v * T + t, with T = 1 + P and
# token 0 of each view being that view's camera token. This matches the
# encoders' own `tokens.view(B, V, T, C).reshape(B, V * T, C)` ordering.


def _frame_matrix(frame_probs: torch.Tensor, num_views: int, tokens_per_view: int):
    """Block-diagonal (V*T, V*T) matrix from per-view frame attention.

    frame_probs: (V, T, T) -- the frame stage runs on a (B*V, T, C) batch, so
    for B=1 the leading dim is exactly the view index.
    """
    n = num_views * tokens_per_view
    mat = torch.zeros(n, n, dtype=frame_probs.dtype)
    for v in range(num_views):
        s = v * tokens_per_view
        mat[s : s + tokens_per_view, s : s + tokens_per_view] = frame_probs[v]
    return mat


def _global_matrix_camera_only(
    global_probs: torch.Tensor, num_views: int, tokens_per_view: int
):
    """(V*T, V*T) matrix for the camera-only global stage of CrossViewCameraViT.

    Camera rows carry the V x V cam<->cam attention; patch rows are identity
    (patch tokens pass through the global stage untouched).
    """
    n = num_views * tokens_per_view
    mat = torch.eye(n, dtype=global_probs.dtype)
    for i in range(num_views):
        row = i * tokens_per_view
        mat[row] = 0.0
        for j in range(num_views):
            mat[row, j * tokens_per_view] = global_probs[i, j]
    return mat


def _block_stage_matrices(vit, recorder, layer_idx, num_views, tokens_per_view):
    """(frame_matrix, global_matrix) for one block, in the flat token space."""
    block = vit.layers[layer_idx]

    frame_probs = recorder.probs[id(block.frame_attention.attention)]  # (V, T, T)
    frame_mat = _frame_matrix(frame_probs, num_views, tokens_per_view)

    global_probs = recorder.probs[id(block.global_attention.attention)]
    if isinstance(vit, CrossViewCameraViT):
        # (B=1, V, V) -> camera-only mixing.
        global_mat = _global_matrix_camera_only(
            global_probs[0], num_views, tokens_per_view
        )
    else:
        # CrossViewViT: global stage already spans all V*T tokens, same order.
        global_mat = global_probs[0]

    return frame_mat, global_mat


def _residual_normalize(mat: torch.Tensor) -> torch.Tensor:
    """Attention-rollout residual mixing: 0.5*(A + I), row-renormalized."""
    aug = mat + torch.eye(mat.shape[0], dtype=mat.dtype)
    return aug / aug.sum(dim=-1, keepdim=True)


def camera_to_patch_maps(vit, recorder, num_views, tokens_per_view, mode: str):
    """Camera-token -> patch attention, shape (V_cam, V_view, P).

    Rows are indexed by camera token, columns by the view whose patches are
    attended to. Each (i, j) slice holds the per-patch attention of camera
    token i onto view j's patches.
    """
    num_layers = len(vit.layers)

    if mode == "last":
        frame_mat, global_mat = _block_stage_matrices(
            vit, recorder, num_layers - 1, num_views, tokens_per_view
        )
        mat = global_mat @ frame_mat
    elif mode == "frame":
        frame_mat, _ = _block_stage_matrices(
            vit, recorder, num_layers - 1, num_views, tokens_per_view
        )
        mat = frame_mat
    elif mode == "rollout":
        n = num_views * tokens_per_view
        mat = torch.eye(n)
        for layer_idx in range(num_layers):
            frame_mat, global_mat = _block_stage_matrices(
                vit, recorder, layer_idx, num_views, tokens_per_view
            )
            mat = _residual_normalize(frame_mat) @ mat
            mat = _residual_normalize(global_mat) @ mat
    else:
        raise ValueError(f"unknown mode '{mode}'")

    cam_rows = torch.stack([mat[v * tokens_per_view] for v in range(num_views)])
    maps = cam_rows.view(num_views, num_views, tokens_per_view)
    return maps[:, :, 1:]  # drop the camera-token column, keep patches only


# ════════════════════════════════════════════════════════════════════════════
# Rendering
# ════════════════════════════════════════════════════════════════════════════


def render_grid(
    images: torch.Tensor,
    maps: torch.Tensor,
    grid_hw: tuple[int, int],
    view_names: list[str],
    title: str,
    out_path: Path,
    *,
    norm: str = "row",
    cmap: str = "inferno",
    alpha: float = 0.6,
    dpi: int = 180,
):
    """V x V grid: rows = camera tokens, cols = views, image + attention overlay.

    images: (V, 3, H, W) in [0, 1]. maps: (V_cam, V_view, P).
    """
    num_views = maps.shape[0]
    gh, gw = grid_hw
    img_hw = images.shape[-2:]

    # Upsample every patch map to pixel resolution once.
    heat = maps.reshape(num_views * num_views, 1, gh, gw)
    heat = F.interpolate(heat, size=img_hw, mode="bilinear", align_corners=False)
    heat = heat.reshape(num_views, num_views, *img_hw)

    # Attention mass per (camera token, view) cell -- the row sums to ~1.
    mass = maps.sum(dim=-1)

    # Per-cell upper bound of the color scale, shape (V_cam, V_view).
    cell_max = heat.amax(dim=(2, 3))
    if norm == "row":  # comparable across a row: one scale per camera token
        vmax = cell_max.amax(dim=1, keepdim=True).expand_as(cell_max)
    elif norm == "cell":  # each cell independently rescaled; spatial shape only
        vmax = cell_max
    elif norm == "global":  # one scale for the whole figure
        vmax = cell_max.amax().expand_as(cell_max)
    else:
        raise ValueError(f"unknown norm '{norm}'")
    vmax = vmax.clamp_min(1e-12)

    rgb = images.permute(0, 2, 3, 1).clamp(0, 1).numpy()

    fig, axes = plt.subplots(
        num_views, num_views, figsize=(2.4 * num_views, 2.55 * num_views)
    )
    axes = axes.reshape(num_views, num_views)

    for i in range(num_views):  # camera token
        for j in range(num_views):  # view
            ax = axes[i, j]
            ax.imshow(rgb[j])
            ax.imshow(
                heat[i, j].numpy(),
                cmap=cmap,
                alpha=alpha,
                vmin=0.0,
                vmax=float(vmax[i, j]),
                interpolation="bilinear",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            pct = f"{100 * mass[i, j]:.1f}%"
            if i == 0:
                ax.set_title(f"{view_names[j]}\n{pct}", fontsize=10, pad=4)
            else:
                ax.set_title(pct, fontsize=9, pad=3)
            if j == 0:
                ax.set_ylabel(f"cam token {i}\n({view_names[i]})", fontsize=9)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    log.info("wrote %s", out_path)


# ════════════════════════════════════════════════════════════════════════════
# Driver
# ════════════════════════════════════════════════════════════════════════════


def resolve_view_names(cfg, num_views: int) -> list[str]:
    cams = OmegaConf.select(cfg, "data.cameras")
    if cams is not None and len(cams) == num_views:
        return [k.replace("_pixels", "") for k in cams]
    return [f"view {v}" for v in range(num_views)]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True,
                    help="Checkpoint dir with config.yaml + lewm_weights.ckpt.")
    ap.add_argument("--out", default="figures/encoder_attention.png")
    ap.add_argument("--mode", default="last", choices=("last", "frame", "rollout"),
                    help="last: last block's global∘frame composition (default). "
                         "frame: last block frame stage only (diagonal). "
                         "rollout: residual attention rollout over all blocks.")
    ap.add_argument("--split", default="val", choices=("val", "train"))
    ap.add_argument("--batch", type=int, default=0,
                    help="Which loader batch to draw samples from.")
    ap.add_argument("--samples", type=int, nargs="+", default=[0],
                    help="Sample indices within the batch; one figure each.")
    ap.add_argument("--time", type=int, default=-1,
                    help="Frame index within the clip (default: last).")
    ap.add_argument("--encoder-type", default=None,
                    choices=("cross_view", "cross_view_camera"),
                    help="Assert the checkpoint's saved wm.encoder.type. Worth passing: "
                         "CrossViewViT and CrossViewCameraViT have byte-identical state "
                         "dicts, so a wrong type loads cleanly and silently visualizes "
                         "the wrong architecture.")
    ap.add_argument("--head-reduce", default="mean", choices=("mean", "max"))
    ap.add_argument("--norm", default="row", choices=("row", "cell", "global"),
                    help="Color scale: per camera-token row (default), per cell, "
                         "or one scale for the whole figure.")
    ap.add_argument("--cmap", default="inferno")
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--dpi", type=int, default=180)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)

    cfg, model, train_loader, val_loader = load_model(Path(args.ckpt), device)
    enc_type = OmegaConf.select(cfg, "wm.encoder.type", default="cross_view")
    log.info("encoder=%s num_views=%s dataset=%s",
             enc_type, cfg.wm.get("num_views", 1), cfg.data.dataset.name)

    if args.encoder_type is not None and args.encoder_type != enc_type:
        raise SystemExit(
            f"--encoder-type={args.encoder_type} but the checkpoint's config.yaml says "
            f"'{enc_type}'. These two architectures share a state dict, so the mismatch "
            "would not have failed loudly -- refusing to guess."
        )

    vit = model.encoder.vit
    if not isinstance(vit, (CrossViewCameraViT, CrossViewViT)):
        raise SystemExit(
            f"encoder type '{enc_type}' has no per-view camera tokens; this script "
            "supports 'cross_view_camera' and 'cross_view' only."
        )
    if args.mode == "frame":
        log.warning("mode=frame: cam token i only queries view i's patches, so the "
                    "off-diagonal cells are empty by construction.")

    loader = val_loader if args.split == "val" else train_loader
    it = iter(loader)
    for _ in range(args.batch + 1):
        batch = next(it)
    pixels = batch["pixels"].float()  # (B, T, V, C, H, W)
    log.info("batch pixels %s", tuple(pixels.shape))

    num_views = pixels.shape[2]
    patch = vit.patch_embeddings.patch_size
    image_size = vit.patch_embeddings.image_size
    grid_hw = (image_size[0] // patch[0], image_size[1] // patch[1])
    tokens_per_view = vit.patch_embeddings.num_patches + 1
    view_names = resolve_view_names(cfg, num_views)

    out = Path(args.out)
    for sample_idx in args.samples:
        if sample_idx >= pixels.shape[0]:
            log.warning("sample %d >= batch size %d, skipping", sample_idx, pixels.shape[0])
            continue

        frame = pixels[sample_idx, args.time]  # (V, C, H, W)
        pixel_values = frame.unsqueeze(0).to(device)  # (1, V, C, H, W)

        with AttentionRecorder(args.head_reduce).attach(vit) as recorder:
            vit(pixel_values)
            maps = camera_to_patch_maps(
                vit, recorder, num_views, tokens_per_view, args.mode
            )

        images = denormalize_imagenet(frame).cpu()
        mass = maps.sum(dim=-1)
        log.info("sample %d cam->view mass:\n%s", sample_idx,
                 "\n".join(f"  cam {i}: " +
                           "  ".join(f"{view_names[j]}={100 * mass[i, j]:5.1f}%"
                                     for j in range(num_views))
                           for i in range(num_views)))

        title = (f"{Path(args.ckpt).name} | encoder={enc_type} | mode={args.mode} | "
                 f"heads={args.head_reduce} | sample {sample_idx}, t={args.time}")
        render_grid(
            images, maps, grid_hw, view_names, title,
            out.with_name(f"{out.stem}_s{sample_idx}_t{args.time}{out.suffix}"),
            norm=args.norm, cmap=args.cmap, alpha=args.alpha, dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
