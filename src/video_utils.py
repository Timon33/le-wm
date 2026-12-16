from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

from src.utils import denormalize_imagenet


def _add_label(
    img: Image.Image, text: str, height: int = 36, success: bool | None = None
) -> Image.Image:
    labeled = Image.new("RGB", (img.width, img.height + height), (40, 40, 40))
    draw = ImageDraw.Draw(labeled)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18
        )
    except (OSError, IOError):
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    text_y = (height - (bbox[3] - bbox[1])) // 2
    draw.text((6, text_y), text, fill="white", font=font)
    if success is not None:
        status_text = "SUCCESS" if success else "FAILURE"
        status_color = (0, 200, 0) if success else (220, 50, 50)
        s_bbox = draw.textbbox((0, 0), status_text, font=font)
        s_tw = s_bbox[2] - s_bbox[0]
        s_y = (height - (s_bbox[3] - s_bbox[1])) // 2
        draw.text(
            (img.width - s_tw - 6, s_y), status_text, fill=status_color, font=font
        )
    labeled.paste(img, (0, height))
    return labeled


def create_videos(
    pixel_observations: torch.Tensor,
    expert_pixels: torch.Tensor,
    goal_pixels: torch.Tensor,
    output_dir: Path,
    fps: int = 10,
    label_height: int = 36,
    successes: np.ndarray | None = None,
    start_index: int = 0,
):
    """Render side-by-side model/expert/goal videos, one per env.

    ``start_index`` offsets the output filenames so successive eval batches
    write into the same directory without overwriting each other.
    """
    B = pixel_observations.shape[0]
    T = pixel_observations.shape[1]

    # Multiview tensors carry a view dim at axis 2: (B, T, V, 3, H, W).
    # Select view 0 for visualization so the video stays single-view.
    # expert_pixels: (B, T, V, 3, H, W) -> (B, T, H, W, 3)
    expert_denorm = denormalize_imagenet(expert_pixels.cpu().select(2, 0)).permute(
        0, 1, 3, 4, 2
    )
    expert_denorm = (expert_denorm * 255).byte()

    # goal_pixels: (B, 1, V, 3, H, W) -> view 0, drop sample dim -> (B, H, W, 3)
    goal_denorm = denormalize_imagenet(
        goal_pixels.cpu().select(2, 0).squeeze(1)
    ).permute(0, 2, 3, 1)
    goal_denorm = (goal_denorm * 255).byte()

    # pixel_observations: (B, T, V, 3, H, W) -> view 0 -> (B, T, H, W, 3)
    model_denorm = denormalize_imagenet(pixel_observations.select(2, 0)).permute(
        0, 1, 3, 4, 2
    )
    model_pixels = (model_denorm * 255).byte()

    model_h, model_w = model_pixels.shape[2], model_pixels.shape[3]

    output_dir.mkdir(parents=True, exist_ok=True)

    for b in range(B):
        model_frames = model_pixels[b]
        expert_frames = expert_denorm[b]
        goal_frame = goal_denorm[b]

        T_expert = expert_frames.shape[0]
        if T_expert < T:
            pad = T - T_expert
            last_frame = expert_frames[-1:].expand(pad, *expert_frames.shape[1:])
            expert_frames = torch.cat([expert_frames, last_frame], dim=0)
        else:
            expert_frames = expert_frames[:T]

        goal_repeated = goal_frame.expand(T, *goal_frame.shape)

        env_success = bool(successes[b].any()) if successes is not None else None

        frames_np = []
        for t in range(T):
            m_img = Image.fromarray(model_frames[t].numpy())
            e_img = Image.fromarray(expert_frames[t].numpy()).resize(
                (model_w, model_h), Image.Resampling.BILINEAR
            )
            g_img = Image.fromarray(goal_repeated[t].numpy()).resize(
                (model_w, model_h), Image.Resampling.BILINEAR
            )

            m_labeled = _add_label(m_img, "Model", label_height, success=env_success)
            e_labeled = _add_label(e_img, "Expert", label_height)
            g_labeled = _add_label(g_img, "Goal", label_height)

            w = m_labeled.width + e_labeled.width + g_labeled.width
            h = m_labeled.height
            pad_w = w % 2
            pad_h = h % 2
            combined = Image.new("RGB", (w + pad_w, h + pad_h))
            combined.paste(m_labeled, (0, 0))
            combined.paste(e_labeled, (m_labeled.width, 0))
            combined.paste(g_labeled, (m_labeled.width + e_labeled.width, 0))

            frames_np.append(np.array(combined))

        clip = ImageSequenceClip(frames_np, fps=fps)
        clip.write_videofile(
            str(output_dir / f"env_{start_index + b:04d}.mp4"),
            logger=None,
            codec="libx264",
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )

    print(f"Saved {B} videos to {output_dir}")
