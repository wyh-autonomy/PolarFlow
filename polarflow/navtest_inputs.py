import numpy as np
import torch
import torch.nn.functional as F

CAMERAS = ("cam_f0", "cam_l0", "cam_r0")


def image_tensor(image, camera):
    rgb = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255.0
    rgb = F.interpolate(rgb[None], (256, 512), mode="bilinear", align_corners=False, antialias=True)[0]
    rgb = (rgb - rgb.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / rgb.new_tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]
    if camera == "cam_f0":
        return rgb
    return rgb[:, 96:, -368:] if camera == "cam_l0" else rgb[:, 96:, :368]


def camera_rays(camera, name, pose):
    height, width = camera.image.shape[:2]
    front = name == "cam_f0"
    y, x = np.indices((16, 32) if front else (10, 23))
    x = (16 * x.ravel() + 8 + (144 if name == "cam_l0" else 0)) * width / 512 - 0.5
    y = (16 * y.ravel() + 8 + (0 if front else 96)) * height / 256 - 0.5
    pixels = np.stack((x, y, np.ones_like(x)))
    rays = np.linalg.solve(np.asarray(camera.intrinsics, dtype=np.float64), pixels).T
    px, py, yaw = np.asarray(pose, np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[c, -s, 0, px], [s, c, 0, py], [0, 0, 1, 0], [0, 0, 0, 1]])
    extrinsics = np.eye(4)
    extrinsics[:3, :3] = camera.sensor2lidar_rotation
    extrinsics[:3, 3] = camera.sensor2lidar_translation
    transform = local @ extrinsics
    rays = rays @ transform[:3, :3].T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    origins = np.broadcast_to(transform[:3, 3], rays.shape)
    return torch.from_numpy(np.concatenate([origins, rays], axis=1).astype(np.float32))


def observations(agent_input):
    cameras, states = agent_input.cameras, agent_input.ego_statuses
    if len(cameras) != 4 or len(states) != 4 or any(s.in_global_frame for s in states):
        raise ValueError("Expected four observations in the current ego frame")
    poses = np.asarray([s.ego_pose for s in states], dtype=np.float64)
    if not np.isfinite(poses).all() or not np.allclose(poses[-1], 0, atol=1e-4):
        raise ValueError("Missing or invalid local pose")
    history = np.zeros((4, 8), dtype=np.float64)
    for i, state in enumerate(states):
        c, s = np.cos(poses[i, 2]), np.sin(poses[i, 2])
        rotation = np.array([[c, -s], [s, c]])
        for offset, vector in ((0, state.ego_velocity), (2, state.ego_acceleration)):
            if np.isfinite(vector).all():
                history[i, offset : offset + 2] = rotation @ vector
        if np.isfinite(state.driving_command).all():
            history[i, 4:] = state.driving_command
    speed = states[-1].ego_velocity[0]
    if not np.isfinite(speed):
        speed = np.polyfit(np.arange(-3, 1) * 0.5, poses[:, 0], 2)[1]
    history[-1, 0] = speed
    motion = torch.tensor(history, dtype=torch.float32)

    images, rays = [], []
    for name in CAMERAS:
        views = [getattr(frame, name) for frame in cameras]
        images.append(torch.stack([image_tensor(view.image, name) for view in views], dim=1))
        rays.append(torch.stack([camera_rays(views[i], name, poses[i]) for i in (1, 3)]))
    return {
        "history": motion,
        "ego": motion[-1, :4],
        "navigation": motion[-1, 4:],
        "v0": motion[-1, 0],
        "images": images[0],
        "side_images": torch.stack(images[1:]).half(),
        "camera_geometry_front": rays[0],
        "camera_geometry_side": torch.stack(rays[1:]),
    }


class NavtestInputs(torch.utils.data.Dataset):
    def __init__(self, data_root, split):
        from navsim.common.dataclasses import SensorConfig
        from navsim.common.dataloader import SceneLoader

        sensors = SensorConfig.build_no_sensors()
        for name in CAMERAS:
            setattr(sensors, name, [0, 1, 2, 3])
        self.scenes = SceneLoader(
            data_root / "navsim_logs/test", data_root / "sensor_blobs/test", split, sensors
        )
        self.tokens = self.scenes.tokens
        if len(self.tokens) != len(split.tokens) or set(self.tokens) != set(split.tokens):
            raise ValueError("Test logs do not match the navtest split")

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        token = self.tokens[index]
        return token, observations(self.scenes.get_agent_input_from_token(token))
