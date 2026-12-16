import gymnasium as gym
from stable_worldmodel.envs.ogbench.cube_env import CubeEnv
import numpy as np


def create_multiview_env_class(camera_config):
    """
    Dynamically creates a subclass of CubeEnv that injects custom cameras
    (both static and wrist-mounted) into the MuJoCo scene.
    """

    class DynamicMultiviewCubeEnv(CubeEnv):
        def __init__(self, *args, **kwargs):
            # Ensure multiview is enabled by default for this custom env
            kwargs["multiview"] = kwargs.get("multiview", True)
            super().__init__(*args, **kwargs)
            self.custom_camera_names = sorted(camera_config.keys())

        def add_objects(self, arena_mjcf):
            # 1. Add standard objects (cubes, robot, default cameras)
            super().add_objects(arena_mjcf)

            # Map user config names to compiled names
            self.compiled_camera_names = {}

            # 2. Add custom cameras based on the configuration
            for cam_name, cam_params in camera_config.items():
                cam_type = cam_params.get("type", "static")

                # Collect all parameters from config, excluding internal 'type' key
                camera_kwargs = {k: v for k, v in cam_params.items() if k != "type"}

                if cam_type == "static":
                    if cam_name not in self.cameras:
                        # Mount to the global worldbody
                        new_cam = arena_mjcf.worldbody.add(
                            "camera", name=cam_name, **camera_kwargs
                        )
                        # Add to self.cameras so domain randomization (camera jitter) applies to it
                        self.cameras[cam_name] = camera_kwargs
                        self.compiled_camera_names[cam_name] = new_cam.full_identifier
                    else:
                        # Override existing camera
                        cam = arena_mjcf.find("camera", cam_name)
                        if cam is not None:
                            for attr, val in camera_kwargs.items():
                                setattr(cam, attr, val)
                            self.compiled_camera_names[cam_name] = cam.full_identifier
                        self.cameras[cam_name] = camera_kwargs

                elif cam_type == "wrist":
                    # Find the gripper base to mount the camera on the end-effector
                    gripper_base = arena_mjcf.find("body", "ur5e/robotiq/base")
                    if gripper_base is not None:
                        new_cam = gripper_base.add(
                            "camera", name=cam_name, **camera_kwargs
                        )
                        self.compiled_camera_names[cam_name] = new_cam.full_identifier
                    else:
                        print(
                            f"Warning: Could not find gripper base to mount wrist camera '{cam_name}'"
                        )

        def render_multiview(self, *args, **kwargs):
            """
            Override to capture images from all dynamically configured cameras.
            """
            if not self._multiview:
                # Fallback to the first configured camera if multiview is disabled
                camera = (
                    self.custom_camera_names[0]
                    if self.custom_camera_names
                    else "front_pixels"
                )
                compiled_name = self.compiled_camera_names.get(camera, camera)
                return self.render(camera=compiled_name, *args, **kwargs)

            # Render an image for every camera defined in our config
            rendered_views = {}
            for config_name in self.custom_camera_names:
                compiled_name = self.compiled_camera_names.get(config_name, config_name)
                rendered_views[config_name] = self.render(
                    camera=compiled_name, *args, **kwargs
                )

            return rendered_views

        def modify_mjcf_model(self, mjcf_model):
            # We override this to ensure that camera perturbation works for our dynamic cameras
            # instead of the hardcoded 'front_pixels' and 'side_pixels'

            # Call parent to do the floor, light, etc.
            # But wait, parent's modify_mjcf_model hardcodes camera names.
            # Let's let the parent do its thing (it might fail if it doesn't find the cameras or we can just
            # override the camera perturbation part here).
            # Actually, looking at parent:
            # cameras_to_vary = ['front_pixels', 'side_pixels'] if self._multiview else ['front_pixels']
            # Since those cameras still exist (added by super().add_objects), it will perturb them.
            # We should perturb our custom static cameras as well.

            mjcf_model = super().modify_mjcf_model(mjcf_model)

            from stable_worldmodel.envs.utils import perturb_camera_angle

            camera_angle_changed = False
            for i, cam_name in enumerate(self.custom_camera_names):
                cam_params = camera_config[cam_name]
                if cam_params.get("type", "static") == "static":
                    cam = mjcf_model.find("camera", cam_name)
                    if cam is not None:
                        # Assuming variation_space['camera']['angle_delta'] has enough dimensions
                        # If not, we might just skip perturbing dynamic cameras or use the first delta
                        # The parent has shape (2, 2) for multiview. We'll just use i % 2 to not crash.
                        delta_idx = (
                            i
                            % self.variation_space["camera"]["angle_delta"].value.shape[
                                0
                            ]
                        )
                        delta = self.variation_space["camera"]["angle_delta"].value[
                            delta_idx
                        ]

                        cam.xyaxes = perturb_camera_angle(
                            self.cameras[cam_name]["xyaxes"],
                            delta,
                        )
                        camera_angle_changed = camera_angle_changed or not np.allclose(
                            cam.xyaxes, self.cameras[cam_name]["xyaxes"]
                        )

            if camera_angle_changed:
                self.mark_dirty()

            return mjcf_model

    return DynamicMultiviewCubeEnv


def register_multiview_env(env_id, camera_config, max_episode_steps=50):
    """
    Creates and registers the dynamic environment with Gymnasium.
    """
    env_class = create_multiview_env_class(camera_config)
    gym.register(id=env_id, entry_point=env_class, max_episode_steps=max_episode_steps)
    return env_id
