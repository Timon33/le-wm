import os
from pathlib import Path

import imageio
import numpy as np
from omegaconf import OmegaConf
import stable_worldmodel as swm
from multiview_env import register_multiview_env
from generate_dataset import CustomExpertPolicy


def record_video_grid(
    world,
    video_path,
    viewname,
    n_cols=2,
    max_steps=500,
    fps=30,
    seed=None,
    options=None,
):
    """Records rollout videos for each environment with a grid layout."""
    viewname = [viewname] if isinstance(viewname, str) else viewname
    video_dir = Path(video_path)
    video_dir.mkdir(parents=True, exist_ok=True)

    out = [
        imageio.get_writer(
            video_dir / f"env_{i}.mp4",
            fps=fps,
            codec="libx264",
        )
        for i in range(world.num_envs)
    ]

    world.reset(seed, options)

    def get_grid_frame(env_idx):
        frames = []
        for v_name in viewname:
            frame_data = world.infos[v_name][env_idx]
            if frame_data.ndim > 3:
                frame_data = frame_data[-1]
            frames.append(frame_data)

        # Grid logic: group frames into rows of n_cols
        rows = []
        for i in range(0, len(frames), n_cols):
            row_frames = frames[i : i + n_cols]
            # Pad the last row with black frames if necessary
            while len(row_frames) < n_cols:
                row_frames.append(np.zeros_like(frames[0]))
            rows.append(np.hstack(row_frames))
        return np.vstack(rows)

    # Initial frame
    for i, o in enumerate(out):
        o.append_data(get_grid_frame(i))

    # Rollout
    from tqdm import tqdm

    for _ in tqdm(range(max_steps), desc="Recording video"):
        world.step()
        for i, o in enumerate(out):
            o.append_data(get_grid_frame(i))

    for o in out:
        o.close()
    print(f"Video saved to {video_path}")


def record_multiview_video():
    # 1. Load the camera configuration
    config_path = "./config/data/ogb_cube.yaml"
    config = OmegaConf.load(config_path)

    camera_config = OmegaConf.to_container(config.cameras, resolve=True)
    env_id = "swm/MultiviewCubeDemo-v0"

    print(f"Registering dynamic environment '{env_id}' from {config_path}...")
    register_multiview_env(env_id, camera_config, max_episode_steps=200)

    # 2. Initialize the world
    # multiview=True tells swm to expect multiple camera outputs
    print("Initializing world...")
    world = swm.World(
        env_name=env_id,
        image_shape=(224, 224),
        num_envs=1,
        multiview=True,
        mode="data_collection",
        visualize_info=False,  # Don't show goal ghost outline
        terminate_at_goal=False,  # Continue after reaching goal
        max_episode_steps=200,
    )

    # 3. Set a policy
    print("Setting custom expert policy for dataset generation...")
    policy = CustomExpertPolicy()
    world.set_policy(policy)

    # 4. Define the views to stack vertically in the video
    # AddPixelsWrapper in stable-worldmodel prefixes camera names with 'pixels.'
    views_to_stack = [f"pixels.{cam}" for cam in camera_config.keys()]

    video_dir = "../videos/multiview_demo"
    os.makedirs(video_dir, exist_ok=True)

    print(f"Recording video (2 columns) with views: {views_to_stack}...")
    # record_video_grid arrange views in a n_cols grid
    record_video_grid(
        world,
        video_path=video_dir,
        viewname=views_to_stack,
        max_steps=200,
        fps=10,
        n_cols=2,
    )

    print(f"✅ Success! Stacked video saved in {video_dir}/env_0.mp4")
    world.close()


if __name__ == "__main__":
    record_multiview_video()
