"""Stitch per-variant eval rollouts into one Expert | <models...> | Goal strip.

``src/eval.py`` writes one ``Model | Expert | Goal`` composite per episode, per
run. This script crops the model panel out of each variant's video and lays
them side by side against a single shared expert and goal panel.

That is only meaningful if every run evaluated the *same* task at that index.
It is easy for that to silently not hold: ``build_eval_tasks`` draws the whole
episode set with one ``rng.choice(..., size=num_eval)`` call, so runs that
differ in ``num_eval`` sample different tasks even under an identical seed.
Since the expert and goal panels are functions of the task alone, they must
match across aligned runs -- so this script compares them and refuses to write
a misleading video when they do not. Use --max-mad to retune the gate, and
check it against a shuffled control (printed) rather than an absolute number.

Example:
    python scripts/make_comparison_video.py --episode 3 --out videos/comparison_ep3.mp4 \
        Baseline=videos/baseline/lewm_weights \
        cvc=videos/cross_view_camera/lewm_weights \
        cv=videos/multiview_full_num_layer_6/lewm_weights
"""

import argparse
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
from PIL import Image, ImageDraw, ImageFont

# Panel geometry written by src/video_utils.create_videos: a label band on top,
# then three square panels (model, expert, goal) side by side.
LABEL_HEIGHT = 36
PANEL_ORDER = ("model", "expert", "goal")


def _font(size: int = 18):
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size
        )
    except (OSError, IOError):
        return ImageFont.load_default()


def resolve_episode(spec: str, episode: int) -> Path:
    """Accept a video file, or a directory to look the episode up in.

    Filenames are zero-padded, but the width has changed across versions of
    create_videos (env_000 vs env_0000), so try both.
    """
    path = Path(spec)
    if path.is_file():
        return path
    for width in (4, 3, 5):
        candidate = path / f"env_{episode:0{width}d}.mp4"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no env_*.mp4 for episode {episode} under {path}")


def read_panels(path: Path) -> dict[str, np.ndarray]:
    """Decode one composite video into its three panel stacks, (T, H, W, 3) RGB."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame[:, :, ::-1])  # BGR -> RGB
    cap.release()
    if not frames:
        raise RuntimeError(f"decoded no frames from {path}")

    stack = np.stack(frames)[:, LABEL_HEIGHT:]  # drop the label band
    width = stack.shape[2] // len(PANEL_ORDER)
    return {
        name: stack[:, :, i * width : (i + 1) * width]
        for i, name in enumerate(PANEL_ORDER)
    }


def check_alignment(panels: dict[str, dict], max_mad: float) -> None:
    """Fail unless every run's expert/goal panels agree, i.e. same underlying task.

    Also prints a shuffled control (expert frame 0 of run A vs a *later* frame
    of run B). Matched pairs scoring no better than the control means the runs
    are not aligned, whatever the absolute numbers look like.
    """
    labels = list(panels)
    worst = 0.0
    print("alignment check (mean abs diff over expert/goal panels):")

    for a, b in itertools.combinations(labels, 2):
        n = min(len(panels[a]["expert"]), len(panels[b]["expert"]))
        idx = np.linspace(0, n - 1, min(n, 8), dtype=int)
        expert = np.abs(
            panels[a]["expert"][idx].astype(np.float32)
            - panels[b]["expert"][idx].astype(np.float32)
        ).mean()
        goal = np.abs(
            panels[a]["goal"][0].astype(np.float32)
            - panels[b]["goal"][0].astype(np.float32)
        ).mean()
        # Control: deliberately mispair frames. Aligned runs should score
        # markedly *better* than this; comparable means unaligned.
        control = np.abs(
            panels[a]["expert"][0].astype(np.float32)
            - panels[b]["expert"][n // 2].astype(np.float32)
        ).mean()
        worst = max(worst, expert, goal)
        flag = "OK" if max(expert, goal) <= max_mad else "MISALIGNED"
        print(
            f"  {a:>12s} vs {b:<12s} expert={expert:6.2f} goal={goal:6.2f} "
            f"(shuffled control={control:6.2f})  {flag}"
        )

    if worst > max_mad:
        sys.exit(
            f"\nERROR: expert/goal panels disagree (worst {worst:.2f} > "
            f"--max-mad {max_mad}).\nThese runs evaluated different tasks at this "
            "index, so a side-by-side strip would compare unrelated rollouts.\n"
            "Re-run src/eval.py for every checkpoint with identical seed, "
            "num_eval, goal_offset_steps, eval_budget and dataset."
        )


def label_panel(frame: np.ndarray, text: str, height: int = LABEL_HEIGHT) -> Image.Image:
    img = Image.fromarray(frame)
    out = Image.new("RGB", (img.width, img.height + height), (40, 40, 40))
    draw = ImageDraw.Draw(out)
    font = _font()
    bbox = draw.textbbox((0, 0), text, font=font)
    draw.text(
        ((img.width - (bbox[2] - bbox[0])) // 2, (height - (bbox[3] - bbox[1])) // 2),
        text,
        fill="white",
        font=font,
    )
    out.paste(img, (0, height))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="+",
        metavar="LABEL=PATH",
        help="ordered model variants, e.g. Baseline=videos/baseline/lewm_weights",
    )
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument(
        "--max-mad",
        type=float,
        default=6.0,
        help="max expert/goal mean-abs-diff before the runs count as unaligned",
    )
    parser.add_argument(
        "--i-know-these-are-unaligned",
        action="store_true",
        help="skip the alignment gate; the result does NOT compare like with like",
    )
    args = parser.parse_args()

    panels = {}
    for source in args.sources:
        if "=" not in source:
            sys.exit(f"expected LABEL=PATH, got '{source}'")
        label, _, spec = source.partition("=")
        path = resolve_episode(spec, args.episode)
        panels[label] = read_panels(path)
        print(f"loaded {label:>12s}  {len(panels[label]['model']):3d} frames  {path}")

    if len(panels) > 1:
        if args.i_know_these_are_unaligned:
            print("\n!! alignment gate SKIPPED -- output compares unrelated rollouts !!\n")
        else:
            check_alignment(panels, args.max_mad)

    first = next(iter(panels.values()))
    n_frames = max(len(p["model"]) for p in panels.values())

    def at(stack: np.ndarray, t: int) -> np.ndarray:
        """Hold the last frame for runs that terminated early."""
        return stack[min(t, len(stack) - 1)]

    frames = []
    for t in range(n_frames):
        strip = [label_panel(at(first["expert"], t), "Expert")]
        strip += [label_panel(at(p["model"], t), label) for label, p in panels.items()]
        strip.append(label_panel(first["goal"][0], "Goal"))

        width = sum(p.width for p in strip)
        height = strip[0].height
        # libx264 with yuv420p needs even dimensions.
        combined = Image.new("RGB", (width + width % 2, height + height % 2))
        x = 0
        for panel in strip:
            combined.paste(panel, (x, 0))
            x += panel.width
        frames.append(np.array(combined))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ImageSequenceClip(frames, fps=args.fps).write_videofile(
        str(args.out), logger=None, codec="libx264", ffmpeg_params=["-pix_fmt", "yuv420p"]
    )
    print(f"\nwrote {args.out}  ({n_frames} frames, {len(panels) + 2} panels)")


if __name__ == "__main__":
    main()
