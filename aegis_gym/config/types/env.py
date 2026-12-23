from dataclasses import dataclass

from .base_cfg import BaseCfg
from .enum_types import CamerasSetup


@dataclass(slots=True)
class SceneCameraCfg(BaseCfg):
    """Pinhole model of the real scene camera's (cropped) image, the principal point in its centre."""

    pos: list[float]  # [m] in the robot base frame
    quat: list[float]  # (w, x, y, z) of the optical frame: x right, y down, z forward
    fov: float  # [deg] vertical


@dataclass(slots=True)
class EnvCfg(BaseCfg):
    env_name: str
    num_envs: int
    num_obs: int
    num_actions: int
    action_max_linear_speed: float
    action_max_angular_speed: float
    episode_length_s: float
    max_steps: int | None
    ctrl_dt: float
    policy_dt: float
    cameras_setup: CamerasSetup
    image_resolution: tuple[int, int]
    use_rasterizer: bool
    visualize_camera: bool
    visualize_cell: bool
    table_size: list[float]
    workbench_size: list[float]
    env_specific_dict: dict
    obs_lead_s: float = 0.01
    # the sim table's friction; Genesis takes the larger of the two touching surfaces' coefficients, so an object on the
    # table never slides below it: keep it low (e.g. 0.01) for the object's own friction and its domain
    # randomization to decide the object-table friction
    table_friction: float = 0.6
    # None: the nominal URDF pose and 38 deg, as in the runs before the calibration (their stored
    # configs have no such entry, so their policies are still evaluated with the camera they know)
    scene_camera: SceneCameraCfg | None = None
