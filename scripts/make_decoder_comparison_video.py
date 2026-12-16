#!/usr/bin/env python
"""Side-by-side novel-view decoder video: ground truth | model_a | model_b | ...

Each `train_decoder` run fits a decoder on a *frozen* encoder and reconstructs
one held-out camera (`decoder.target_view`) that no encoder ever saw. This
script replays a single validation episode through several such runs and lays
their reconstructions next to the real novel view, so the comparison is "same
frames, same camera, different latent".

Unlike scripts/make_comparison_video.py -- which stitches independently
rendered eval rollouts and therefore has to *check* the runs saw the same task
-- alignment here is structural: one dataset, one clip, one set of ground-truth
frames, fed to every model. What still has to be checked is that the runs agree
on the data they were trained against (dataset, frameskip, seed, split,
target_view); a decoder trained on a different camera or split is not
comparable, so the script refuses to mix those.

Needs the trained checkpoints and the 5-camera dataset.

Example:
    python scripts/make_decoder_comparison_video.py \
        --ckpt baseline=$HOME/.stable_worldmodel/checkpoints/decoder_novel_view_baseline \
        --ckpt cv=$HOME/.stable_worldmodel/checkpoints/decoder_novel_view \
        --episode 0 --num-frames 20 --out videos/novel_view_comparison.mp4
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
from omegaconf import DictConfig, OmegaConf, open_dict
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Same import shims the training entrypoint / other probe scripts use, so that
# `initialize_world_model` and the pickled modules resolve cleanly.
import src.jepa as jepa  # noqa: E402
import src.module as module  # noqa: E402

sys.modules["jepa"] = jepa
sys.modules["module"] = module

from make_comparison_video import label_panel  # noqa: E402
from src.module import LeWMDecoder  # noqa: E402
from src.train import initialize_world_model  # noqa: E402
from src.utils import (  # noqa: E402
    _compute_train_val_indices,
    denormalize_imagenet,
    get_val_dataset,
)

# Config keys that must agree across runs for the comparison to mean anything:
# they decide which frames exist, how they are split, and which camera is the
# target. `wm.encoder` and `decoder.encoder_views` are deliberately *not* here
# -- differing there is the whole point of the comparison.
SHARED_KEYS = (
    "data.dataset.name",
    "data.dataset.frameskip",
    "data.dataset.keys_to_merge.pixels",
    "decoder.target_view",
    "seed",
    "img_size",
    "loader.train_split",
    "loader.val_split",
)


def _get(cfg: DictConfig, dotted: str):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return OmegaConf.to_container(node) if OmegaConf.is_config(node) else node


def check_comparable(cfgs: dict[str, DictConfig]) -> None:
    """Refuse to compare decoders trained on different data or a different camera."""
    labels = list(cfgs)
    reference = labels[0]
    problems = []
    for key in SHARED_KEYS:
        values = {label: _get(cfg, key) for label, cfg in cfgs.items()}
        if any(v != values[reference] for v in values.values()):
            problems.append(f"  {key}: " + ", ".join(f"{k}={v!r}" for k, v in values.items()))

    if problems:
        sys.exit(
            "ERROR: these runs are not comparable -- they disagree on:\n"
            + "\n".join(problems)
            + "\nA decoder trained on a different dataset, split or target view "
            "reconstructs a different thing, so a side-by-side strip would be "
            "misleading."
        )
    print("comparability check OK: same dataset, split, frameskip and target view")


def load_decoder_model(ckpt_dir: Path, device: str):
    """Rebuild the frozen encoder + trained decoder from a train_decoder run dir.

    Mirrors src/train_decoder.run: the encoder is rebuilt at the view count the
    *pretrained* checkpoint used (which the saved config already records, since
    train_decoder writes cfg out after spoofing wm.num_views), then the decoder
    is attached before the Lightning state dict is loaded in one go.
    """
    cfg = OmegaConf.load(ckpt_dir / "config.yaml")
    encoder_views = list(cfg.decoder.encoder_views)

    with open_dict(cfg):
        cfg.wm.num_views = len(encoder_views)

    model = initialize_world_model(cfg)
    model.decoder = LeWMDecoder(
        embed_dim=cfg.wm.get("embed_dim", model.encoder.vit.config.hidden_size),
        hidden_dim=model.encoder.vit.config.hidden_size,
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
        num_layers=cfg.decoder.num_layers,
        num_heads=cfg.decoder.num_heads,
    )

    ckpt_path = ckpt_dir / "lewm_decoder_weights.ckpt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    # spt.Module wraps the world model as `model.`; torch.compile adds `_orig_mod.`.
    # Everything else in the state dict (the unused SIGReg buffers) is dropped.
    cleaned = {}
    for key, value in state.items():
        key = key.replace("_orig_mod.", "")
        if key.startswith("model."):
            cleaned[key[len("model.") :]] = value

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"  [warn] {len(missing)} missing keys (e.g. {missing[:3]})")
    if unexpected:
        print(f"  [warn] {len(unexpected)} unexpected keys (e.g. {unexpected[:3]})")

    model = model.to(device).eval()
    model.requires_grad_(False)
    print(
        f"  encoder={cfg.wm.encoder.type} views={encoder_views} "
        f"target_view={cfg.decoder.target_view} epoch={ckpt.get('epoch')}"
    )
    return cfg, model, encoder_views


def pick_episode_clip(dataset, cfg: DictConfig, num_frames: int, episode: int, start: int):
    """Return one validation clip covering `num_frames` consecutive (skipped) steps.

    A clip of the dataset is already a contiguous, frameskip-strided window, so
    asking for `num_steps=num_frames` makes a single clip *be* the video --
    no stitching of per-frame lookups, and no risk of ordering mistakes.
    """
    clip_ds = dataset.clone_for_num_steps(num_frames)
    _, val_indices = _compute_train_val_indices(clip_ds, cfg, verbose=False)

    if not val_indices:
        sys.exit(
            f"no validation clip is long enough for --num-frames {num_frames} "
            f"(span {num_frames * clip_ds.frameskip} steps). Lower --num-frames."
        )

    # clip_indices entries are (episode_rank, start_step); group the val clips
    # by episode so --episode selects a scene, not an arbitrary window.
    by_episode: dict[int, list[int]] = {}
    for idx in val_indices:
        ep_rank, clip_start = clip_ds.clip_indices[idx]
        by_episode.setdefault(int(ep_rank), []).append(clip_start)

    ep_ranks = sorted(by_episode)
    print(f"{len(ep_ranks)} validation episodes admit a {num_frames}-frame clip")
    if not 0 <= episode < len(ep_ranks):
        sys.exit(f"--episode {episode} out of range (0..{len(ep_ranks) - 1})")

    ep_rank = ep_ranks[episode]
    starts = sorted(by_episode[ep_rank])
    if not 0 <= start < len(starts):
        sys.exit(
            f"--start {start} out of range for episode {episode} "
            f"(0..{len(starts) - 1} valid clip starts)"
        )
    clip_start = starts[start]

    flat_idx = clip_ds.clip_indices.index((ep_rank, clip_start))
    print(
        f"episode {episode} (rank {ep_rank}), clip start {clip_start}, "
        f"{num_frames} frames at frameskip {clip_ds.frameskip}"
    )
    return clip_ds[flat_idx]


@torch.no_grad()
def reconstruct(model, pixels: torch.Tensor, encoder_views: list[int]) -> torch.Tensor:
    """Decode the target view for every timestep. pixels: (1, T, V, C, H, W) -> (T, C, H, W)."""
    enc_pixels = pixels[:, :, encoder_views]
    emb = model.encode({"pixels": enc_pixels})["emb"]  # (1, T, D)
    recon = model.decoder(emb.reshape(-1, emb.shape[-1]))  # (T, C, H, W)
    return denormalize_imagenet(recon).cpu()


def psnr(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-frame PSNR in [0, 1] pixel space (both inputs already denormalized)."""
    mse = (recon - target).pow(2).flatten(1).mean(1)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def to_uint8(frame: torch.Tensor) -> np.ndarray:
    """(C, H, W) float in [0, 1] -> (H, W, C) uint8."""
    return (frame.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt",
        action="append",
        required=True,
        metavar="LABEL=DIR",
        help="decoder run dir, repeatable; panels appear in the order given",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--episode",
        type=int,
        nargs="+",
        default=[0],
        help="one or more episodes; several are stacked as rows in one video",
    )
    parser.add_argument(
        "--start", type=int, default=0, help="which valid clip start within the episode"
    )
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--gt-label", default="Real novel view")
    parser.add_argument(
        "--show-psnr",
        action="store_true",
        help="append each model's running-average PSNR to its panel label",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    ckpt_dirs: dict[str, Path] = {}
    for spec in args.ckpt:
        if "=" not in spec:
            sys.exit(f"expected LABEL=DIR, got '{spec}'")
        label, _, path = spec.partition("=")
        ckpt_dirs[label] = Path(path).expanduser()

    models = {}
    cfgs = {}
    for label, ckpt_dir in ckpt_dirs.items():
        print(f"loading {label} from {ckpt_dir}")
        cfg, model, encoder_views = load_decoder_model(ckpt_dir, args.device)
        cfgs[label] = cfg
        models[label] = (model, encoder_views)

    check_comparable(cfgs)

    # One dataset, built from the first run's config, feeds every model -- so the
    # ground-truth frames are identical by construction. Deep-copied because
    # dataset setup back-fills cfg.wm.num_views from the *dataset* (5 cameras),
    # which would clobber the per-model encoder view counts.
    data_cfg = copy.deepcopy(next(iter(cfgs.values())))
    dataset, _ = get_val_dataset(data_cfg)
    target_view = int(_get(data_cfg, "decoder.target_view"))

    # One row per episode. Every row runs the same models over the same columns,
    # so the label band is drawn on the top row only and reads as a header for
    # the whole grid.
    rows = []
    for episode in args.episode:
        sample = pick_episode_clip(
            dataset, data_cfg, args.num_frames, episode, args.start
        )
        pixels = sample["pixels"].unsqueeze(0).to(args.device)  # (1, T, V, C, H, W)
        gt = denormalize_imagenet(pixels[0, :, target_view]).cpu()  # (T, C, H, W)

        recons = {}
        for label, (model, encoder_views) in models.items():
            recons[label] = reconstruct(model, pixels, encoder_views)
            scores = psnr(recons[label], gt)
            print(
                f"{label:>10s}  PSNR mean {scores.mean():.2f} dB  "
                f"min {scores.min():.2f} dB"
            )
        rows.append((gt, recons))

    n_frames = min(gt.shape[0] for gt, _ in rows)
    frames = []
    for t in range(n_frames):
        strips = []
        for row_idx, (gt, recons) in enumerate(rows):
            labelled = row_idx == 0
            panels = [(to_uint8(gt[t]), args.gt_label)]
            for label, recon in recons.items():
                text = label
                if args.show_psnr:
                    running = psnr(recon[: t + 1], gt[: t + 1]).mean()
                    text = f"{label}  {running:.1f} dB"
                panels.append((to_uint8(recon[t]), text))

            strips.append(
                [
                    label_panel(img, text) if labelled else Image.fromarray(img)
                    for img, text in panels
                ]
            )

        width = max(sum(p.width for p in strip) for strip in strips)
        height = sum(strip[0].height for strip in strips)
        # libx264 with yuv420p needs even dimensions.
        combined = Image.new("RGB", (width + width % 2, height + height % 2))
        y = 0
        for strip in strips:
            x = 0
            for panel in strip:
                combined.paste(panel, (x, y))
                x += panel.width
            y += strip[0].height
        frames.append(np.array(combined))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ImageSequenceClip(frames, fps=args.fps).write_videofile(
        str(args.out), logger=None, codec="libx264", ffmpeg_params=["-pix_fmt", "yuv420p"]
    )
    print(
        f"\nwrote {args.out}  ({n_frames} frames, {len(rows)} rows x "
        f"{len(models) + 1} panels)"
    )


if __name__ == "__main__":
    main()
