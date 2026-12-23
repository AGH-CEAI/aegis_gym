import math

import numpy as np
import pytest

from aegis_gym.config.config_manager import ConfigManager
from aegis_gym.config.types import EnvCfg, SceneCameraCfg
from aegis_gym.envs.utils.camera_pose import pose_matrix, scene_camera_offset


def _default_env() -> dict:
    return ConfigManager._get_default_config_dict()["env"]


def _project(cfg: SceneCameraCfg, point, size: int) -> np.ndarray:
    """Pixel of a base frame point through the offset, as the renderer sees it."""
    # the URDF link: 1.166 m above the table, looking down
    link = ([0.33, 0.014, 1.166], [0.0, -math.sqrt(0.5), 0.0, math.sqrt(0.5)])
    T = pose_matrix(*link) @ scene_camera_offset(cfg, *map(np.array, link))
    x, y, z, _ = np.linalg.inv(T) @ [*point, 1.0]
    f = size / 2 / math.tan(math.radians(cfg.fov) / 2)
    return np.array([size / 2 + f * x / -z, size / 2 - f * y / -z])


def test_default_scene_camera_reproduces_the_photo():
    """Pixels of the photo of 2026-12-23 (704 x 704 crop), base frame points on the table and above."""
    cfg = EnvCfg.from_dict(_default_env()).scene_camera
    assert isinstance(cfg, SceneCameraCfg)
    for point, pixel in (
        ((0.40, -0.15, 0.03), (215.2, 435.3)),
        ((0.55, 0.15, 0.03), (491.9, 571.7)),
    ):
        assert np.linalg.norm(_project(cfg, point, 704) - pixel) < 3.0


def test_configs_stored_before_the_calibration_keep_the_urdf_camera():
    env = _default_env()
    del env["scene_camera"]
    assert EnvCfg.from_dict(env).scene_camera is None
    assert EnvCfg.from_dict({**env, "scene_camera": None}).scene_camera is None


def test_scene_camera_round_trips_through_a_dict():
    cfg = EnvCfg.from_dict(_default_env())
    assert EnvCfg.from_dict(cfg.as_dict()).scene_camera == cfg.scene_camera


def test_pose_matrix():
    T = pose_matrix([1.0, 2.0, 3.0], [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    assert T @ [1.0, 0.0, 0.0, 1.0] == pytest.approx([1.0, 3.0, 3.0, 1.0])
