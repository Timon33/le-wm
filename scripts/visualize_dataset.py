"""Render episodes of an HDF5 dataset to MP4, one tile per camera.

Reads the pixel columns straight out of the file, so it works on any machine
without a GPU, an env, or the training deps.

Examples:
    # every camera of episode 0, laid out in a grid
    python scripts/visualize_dataset.py --dataset multiview_novel_view

    # a handful of episodes, novel view next to the camera it interpolates
    python scripts/visualize_dataset.py --dataset multiview_novel_view \
        --episodes 0 1 2 --views front_pixels side_right_pixels novel_pixels
"""

import argparse
import os
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # noqa: F401  # registers the Blosc filter used by the datasets
import numpy as np


def resolve_dataset(spec: str) -> Path:
    """Accept a path, or a bare dataset name to look up in the swm cache dir."""
    path = Path(spec).expanduser()
    if path.exists():
        return path

    cache_dir = Path(
        os.getenv("STABLEWM_HOME", os.path.expanduser("~/.stable_worldmodel"))
    )
    for candidate in (
        cache_dir / "datasets" / "ogbench" / f"{path.name}.h5",
        cache_dir / "datasets" / f"{path.name}.h5",
        cache_dir / f"{path.name}.h5",
    ):
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"No dataset at '{spec}', and no match under {cache_dir}. "
        f"Pass a full path to the .h5 file."
    )


def pixel_keys(f: h5py.File, views: list[str] | None) -> list[str]:
    """Resolve the requested cameras to h5 column names, in the given order."""
    available = sorted(k for k in f.keys() if k.startswith("pixels"))
    if not available:
        raise KeyError("Dataset has no 'pixels' or 'pixels.*' columns.")

    if not views:
        return available

    keys = []
    for view in views:
        key = view if view in available else f"pixels.{view}"
        if key not in available:
            raise KeyError(f"View '{view}' not in dataset. Available: {available}")
        keys.append(key)
    return keys


def to_uint8_hwc(frame: np.ndarray) -> np.ndarray:
    if frame.shape[0] == 3 and frame.shape[2] != 3:
        frame = np.transpose(frame, (1, 2, 0))
    if frame.dtype != np.uint8:
        frame = (frame * 255 if frame.max() <= 1.0 else frame).astype(np.uint8)
    return frame


def make_grid(tiles: list[np.ndarray], labels: list[str], n_cols: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    n_rows = (len(tiles) + n_cols - 1) // n_cols
    canvas = np.zeros((n_rows * h, n_cols * w, 3), dtype=np.uint8)

    font_scale = 0.5 * (h / 224)
    thickness = max(1, int(h / 224))
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        y, x = (i // n_cols) * h, (i % n_cols) * w
        canvas[y : y + h, x : x + w] = tile
        if not label:
            continue
        pos = (x + 8, y + int(22 * h / 224))
        # Black outline first so the label stays legible on any background.
        for color, extra in (((0, 0, 0), 2), ((255, 255, 0), 0)):
            cv2.putText(
                canvas,
                label,
                pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness + extra,
                cv2.LINE_AA,
            )
    return canvas


def visualize_episode(
    dataset_path: Path,
    episode_idx: int,
    output_path: Path,
    fps: int = 10,
    views: list[str] | None = None,
    n_cols: int = 3,
    stride: int = 1,
    label_names: list[str] | None = None,
    show_labels: bool = True,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(dataset_path, "r") as f:
        num_episodes = len(f["ep_offset"])
        if episode_idx >= num_episodes:
            raise ValueError(
                f"Episode {episode_idx} is out of bounds (dataset has {num_episodes})."
            )

        start = int(f["ep_offset"][episode_idx])
        end = start + int(f["ep_len"][episode_idx])

        keys = pixel_keys(f, views)
        stacks = [f[k][start:end:stride] for k in keys]

    labels = label_names or [k.removeprefix("pixels.") for k in keys]
    if len(labels) != len(keys):
        raise ValueError(
            f"--label_names has {len(labels)} entries but {len(keys)} views were selected."
        )
    if not show_labels:
        labels = [""] * len(keys)
    n_cols = min(n_cols, len(stacks))
    print(
        f"Episode {episode_idx}: frames {start}-{end - 1} (stride {stride}), "
        f"views {[k.removeprefix('pixels.') for k in keys]}"
    )

    frames = [
        make_grid([to_uint8_hwc(s[t]) for s in stacks], labels, n_cols)
        for t in range(stacks[0].shape[0])
    ]

    from moviepy.editor import ImageSequenceClip

    clip = ImageSequenceClip(frames, fps=fps)
    clip.write_videofile(str(output_path), codec="libx264", logger=None)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to the .h5 file, or a dataset name under $STABLEWM_HOME.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        default=[0],
        help="Episode indices to render (one video each).",
    )
    parser.add_argument(
        "--views",
        type=str,
        nargs="+",
        default=None,
        help="Camera names to tile, in order. Defaults to every camera.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory. Defaults to videos/<dataset name>/.",
    )
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--n_cols", type=int, default=3)
    parser.add_argument(
        "--label_names",
        type=str,
        nargs="+",
        default=None,
        help="Display names for the tiles, in --views order. Defaults to the column names.",
    )
    parser.add_argument(
        "--no_labels",
        action="store_true",
        help="Render the tiles without any text overlay.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Keep every Nth frame. Use 5 to match the training frameskip.",
    )
    args = parser.parse_args()

    dataset_path = resolve_dataset(args.dataset)
    outdir = Path(args.outdir or Path("videos") / dataset_path.stem).expanduser()
    print(f"Dataset: {dataset_path}")

    for episode in args.episodes:
        visualize_episode(
            dataset_path=dataset_path,
            episode_idx=episode,
            output_path=outdir / f"ep_{episode:04d}.mp4",
            fps=args.fps,
            views=args.views,
            n_cols=args.n_cols,
            stride=args.stride,
            label_names=args.label_names,
            show_labels=not args.no_labels,
        )


if __name__ == "__main__":
    main()
