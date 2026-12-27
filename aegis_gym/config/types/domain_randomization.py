from dataclasses import dataclass, field

from .base_cfg import BaseCfg, ToggleCfg


@dataclass(slots=True, frozen=True)
class CutoutCfg(BaseCfg):
    prob: float = 0.3
    min_size: int = 4  # [px], per box side
    max_size: int = 12  # [px], up to the image side
    # boxes per image: 1..count, drawn with the other cut-out parameters
    count: int = 1
    fill: str = "black"  # black, color (a random solid colour per box), noise (uniform, new per frame)
    # each camera gets its own boxes (else the same boxes on all the cameras)
    per_camera: bool = False
    # when new boxes are drawn: "episode" (held for the episode) or "step" (new boxes every env step)
    resample: str = "episode"


@dataclass(slots=True, frozen=True)
class CameraDropoutCfg(BaseCfg):
    # per camera and episode; the policy is not told (a useless image to recognise, not a missing input)
    prob: float = 0.0
    # the dropped steps: from a start in [min_start_steps, max_start_steps] for min_steps..max_steps; max_steps 0:
    # to the end of the episode
    min_start_steps: int = 0
    max_start_steps: int = 0
    min_steps: int = 0
    max_steps: int = 0
    # black, color (a random solid colour per camera), noise (uniform, new per frame), freeze (the last image
    # before the drop, as a stalled stream), exposure (the image strongly under- or overexposed and tinted, constant
    # over the drop), mixed (black, color or noise, drawn per camera and episode), mixed_freeze (mixed or freeze)
    fill: str = "black"
    # the cameras that may drop (`CameraName` values, e.g. "cam_scene"); empty: all
    cameras: list[str] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class TargetOcclusionCfg(BaseCfg):
    """
    A box over the goal (the target) in the images: centred on the goal's projection (+ a random offset),
    drawn per episode, active from a start in [0, max_start_steps] for min_steps..max_steps (max_steps 0: to
    the end of the episode). The sim only (the goal's privileged position); envs without a goal ignore it.
    """

    prob: float = 0.0  # per episode
    cameras: list[str] = field(default_factory=lambda: ["cam_scene"])
    size: list[int] = field(default_factory=lambda: [12, 24])  # [px], the box side
    offset: int = 4  # [px], +- per axis from the goal's projection
    max_start_steps: int = 0
    min_steps: int = 0
    max_steps: int = 0
    fill: str = "color"  # black, color (a random solid colour per episode), noise (uniform, new per frame)


@dataclass(slots=True, frozen=True)
class ArmDistractorCfg(BaseCfg):
    """
    Dark shapes attached to the robot in the images (the cable / energy chain wrapped around the tool,
    without its physics): a segment from a robot link (+ a random offset) in a random, mostly
    horizontal direction, drawn `width` px wide; drawn per episode, then moving with the link. Local by
    default: the tool's links and the camera mounts. The sim only (privileged poses).
    """

    prob: float = 0.0  # per episode
    count: int = 1  # distractors: 1..count
    cameras: list[str] = field(default_factory=lambda: ["cam_scene"])
    links: list[str] = field(
        default_factory=lambda: [
            "wrist_3_link",
            "tool_mount_link",
            "adapter_from_sensor",
            "robotiq_hande_coupler",
            "cam_tool_left",
            "cam_tool_right",
        ]
    )
    length: list[float] = field(default_factory=lambda: [0.04, 0.15])  # [m]
    offset: float = 0.03  # [m], +- per axis from the link origin
    width: list[int] = field(default_factory=lambda: [6, 14])  # [px]
    value: list[float] = field(default_factory=lambda: [0.0, 0.2])  # the grey level


@dataclass(slots=True, frozen=True)
class EnergyChainCfg(BaseCfg):
    """
    The black energy chain along the robot's arm in the images, without its physics: a cubic Bezier curve from
    one of the `start_links` to one of the `end_links` that bulges sideways by `bulge` and swings; its shape is
    drawn per episode, its ends move with the links. The sim only (privileged poses).
    """

    prob: float = 0.0  # per episode
    cameras: list[str] = field(default_factory=lambda: ["cam_scene"])
    start_links: list[str] = field(
        default_factory=lambda: ["forearm_link", "wrist_1_link"]
    )
    end_links: list[str] = field(
        default_factory=lambda: ["wrist_3_link", "tool_mount_link"]
    )
    offset: float = 0.08  # [m], +- per axis from the links' origins
    bulge: list[float] = field(default_factory=lambda: [0.05, 0.22])  # [m]
    swing: float = 0.06  # [m], up to this amplitude
    swing_period_steps: list[int] = field(default_factory=lambda: [50, 150])
    width: list[int] = field(default_factory=lambda: [5, 10])  # [px]
    value: list[float] = field(default_factory=lambda: [0.0, 0.15])  # the grey level


@dataclass(slots=True, frozen=True)
class GlareCfg(BaseCfg):
    """
    Uneven light in the images, constant over the episode: the aluminium profiles behind the table's edge
    (dark horizontal grooves), streaks of light on them (their brightness changes from row to row and fades
    sideways) and soft bright or dark patches anywhere (reflections, shadows).
    """

    prob: float = 0.0  # per episode, of each of the three (drawn separately)
    grooves: list[float] = field(default_factory=lambda: [0.1, 0.45])  # subtracted
    groove_period: list[float] = field(default_factory=lambda: [2.5, 6.0])  # [rows]
    cameras: list[str] = field(default_factory=lambda: ["cam_scene"])
    # the background's part of the image from the top, 0: no streaks
    background_share: float = 0.53
    streaks: list[float] = field(default_factory=lambda: [-0.2, 0.6])  # added
    patches: int = 3  # 1..patches
    patch: list[float] = field(default_factory=lambda: [-0.25, 0.3])  # added
    patch_size: list[float] = field(default_factory=lambda: [0.06, 0.3])  # sigma / side


@dataclass(slots=True, frozen=True)
class ImageAugCfg(ToggleCfg):
    per_episode_aug: bool = True
    brightness_jitter: float = 0.25
    contrast_jitter: float = 0.20
    gaussian_noise_std: float = 0.025
    gamma_range: float = 0.25
    channel_jitter: float = 0.05
    blur_prob: float = 0.30
    blur_kernel_size: int = 3
    blur_sigma: float = 0.8
    cutout: CutoutCfg = field(default_factory=CutoutCfg)
    camera_dropout: CameraDropoutCfg = field(default_factory=CameraDropoutCfg)
    arm_distractors: ArmDistractorCfg = field(default_factory=ArmDistractorCfg)
    energy_chain: EnergyChainCfg = field(default_factory=EnergyChainCfg)
    glare: GlareCfg = field(default_factory=GlareCfg)
    target_occlusion: TargetOcclusionCfg = field(default_factory=TargetOcclusionCfg)


@dataclass(slots=True, frozen=True)
class PDGainCfg(ToggleCfg):
    kp_noise: float = 0.10
    kv_noise: float = 0.10


@dataclass(slots=True, frozen=True)
class MaxSpeedCfg(ToggleCfg):
    linear_speed_noise: float = 0.03
    angular_speed_noise: float = 0.03


@dataclass(slots=True, frozen=True)
class CameraPoseCfg(BaseCfg):
    translation_std: float = 0.0
    rotation_std_deg: float = 1.0


@dataclass(slots=True, frozen=True)
class CamerasExtrinsicsCfg(ToggleCfg):
    scene_cam: CameraPoseCfg = field(default_factory=CameraPoseCfg)
    tool_cams: CameraPoseCfg = field(default_factory=CameraPoseCfg)


@dataclass(slots=True, frozen=True)
class CameraFovValueCfg(BaseCfg):
    base_fov: float = 38
    std_deg: float = 2.0


@dataclass(slots=True, frozen=True)
class CamerasFovCfg(ToggleCfg):
    scene_cam: CameraFovValueCfg = field(default_factory=CameraFovValueCfg)
    tool_cams: CameraFovValueCfg = field(
        default_factory=lambda: CameraFovValueCfg(base_fov=30)
    )


@dataclass(slots=True, frozen=True)
class FtSensorNoiseCfg(ToggleCfg):
    """Gaussian measurement noise added to the simulated F/T reading."""

    force_std: list[float] = field(default_factory=lambda: [0.0246, 0.0201, 0.0139])
    force_limit: list[float] = field(default_factory=lambda: [0.074, 0.060, 0.042])
    torque_std: list[float] = field(default_factory=lambda: [0.0016, 0.00225, 0.00038])
    torque_limit: list[float] = field(default_factory=lambda: [0.0048, 0.0068, 0.0011])
    # Lag-1 correlation per axis between consecutive policy steps; 0 is white noise.
    correlation: list[float] = field(
        default_factory=lambda: [0.2, 0.0, 0.0, 0.0, 0.2, 0.0]
    )


@dataclass(slots=True, frozen=True)
class FtSensorBiasCfg(ToggleCfg):
    """A constant F/T offset that survives taring, resampled each episode."""

    force_range: list[float] = field(default_factory=lambda: [0.04, 0.02, 0.03])
    torque_range: list[float] = field(default_factory=lambda: [0.006, 0.003, 0.001])


@dataclass(slots=True, frozen=True)
class ObjectColorCfg(ToggleCfg):
    """The manipulated object's colour per episode, by recolouring its pixels (the sim render
    keeps one colour for all the envs): from `palette` (RGB in [0, 1]) with `palette_prob`, else
    uniform. Needs the object rendered in a neutral grey (push_t: `tee_render_color`)."""

    palette: list[list[float]] = field(default_factory=list)
    palette_prob: float = 1.0


@dataclass(slots=True, frozen=True)
class FtSensorDriftCfg(ToggleCfg):
    """Zero drift since the last tare: a per-episode linear rate (uniform in +-range) plus a
    random walk; both start from zero at every tare and at every episode reset."""

    force_rate_range: list[float] = field(default_factory=lambda: [6e-5, 6e-5, 2e-4])
    torque_rate_range: list[float] = field(default_factory=lambda: [1e-6, 1e-6, 5e-7])
    force_walk_std: list[float] = field(default_factory=lambda: [5e-4, 8e-4, 2.2e-3])
    torque_walk_std: list[float] = field(default_factory=lambda: [4e-5, 3e-5, 1e-5])


@dataclass(slots=True, frozen=True)
class FtSensorImpulseCfg(ToggleCfg):
    """Single-step force kicks on top of the noise: ambient vibrations reaching the sensor.
    Per axis [x, y, z] of the sensor frame, a Poisson rate and a uniform magnitude, random sign."""

    enabled: bool = False
    rate: list[float] = field(default_factory=lambda: [1.0, 1.0, 0.3])  # [1/s]
    magnitude_range: list[float] = field(default_factory=lambda: [0.2, 0.5])  # [N]


@dataclass(slots=True, frozen=True)
class FtSensorDynamicsCfg(ToggleCfg):
    """Dynamic F/T disturbances during motion (cable drag/stiffness + correlated motion noise),
    fitted from real UR5e free-space trajectories."""

    enabled: bool = False
    # Viscous drag [Ns/m] opposing TCP velocity in world XY, sampled uniformly per episode
    viscous_damping_range: list[float] = field(default_factory=lambda: [0.0, 6.0])
    # Position-dependent cable pull [N/m] in world XY relative to episode start, sampled per episode
    cable_stiffness_range: list[float] = field(default_factory=lambda: [0.0, 20.0])
    # Correlated motion-induced residual force std [N] per world axis [x, y, z]
    motion_noise_std: list[float] = field(default_factory=lambda: [0.8, 0.8, 0.3])
    motion_noise_corr: float = 0.5


@dataclass(slots=True, frozen=True)
class AdmittanceDRCfg(ToggleCfg):
    """Per-episode randomization of the simulated A1 admittance dynamics and tracking lag."""

    enabled: bool = False
    mass_scale_range: list[float] = field(default_factory=lambda: [0.8, 1.2])
    stiffness_scale_range: list[float] = field(default_factory=lambda: [0.7, 1.3])
    damping_ratio_scale_range: list[float] = field(default_factory=lambda: [0.8, 1.2])
    tracking_lag_s_range: list[float] = field(default_factory=lambda: [0.045, 0.065])


@dataclass(slots=True, frozen=True)
class ObjectPhysicsDRCfg(ToggleCfg):
    """Per-episode randomization of dynamic scene object friction and mass (e.g. Push-T tee)."""

    enabled: bool = False
    friction_ratio_range: list[float] = field(default_factory=lambda: [0.5, 1.75])
    mass_scale_range: list[float] = field(default_factory=lambda: [0.7, 1.4])


@dataclass(slots=True, frozen=True)
class GoalPoseErrorCfg(ToggleCfg):
    """
    An error of the student's `goal_pose` state term, constant within an episode, as of a goal estimated from the
    camera and latched (`runners/goal_estimator.py`): the student learns to act on an imprecise goal. The
    teacher, the reward and the seeded (evaluation) episodes keep the true goal.
    """

    position_std: float = 0.006  # [m] per axis
    yaw_std_deg: float = 2.5


@dataclass(slots=True, frozen=True)
class DomainRandomizationCfg(ToggleCfg):
    debug_viewer: bool = False

    image_aug: ImageAugCfg = field(default_factory=ImageAugCfg)
    pd_gains: PDGainCfg = field(default_factory=PDGainCfg)
    max_speed: MaxSpeedCfg = field(default_factory=MaxSpeedCfg)

    cameras_extrinsics: CamerasExtrinsicsCfg = field(
        default_factory=CamerasExtrinsicsCfg
    )

    cameras_fov: CamerasFovCfg = field(default_factory=CamerasFovCfg)

    ft_sensor_noise: FtSensorNoiseCfg = field(default_factory=FtSensorNoiseCfg)
    ft_sensor_bias: FtSensorBiasCfg = field(default_factory=FtSensorBiasCfg)
    ft_sensor_drift: FtSensorDriftCfg = field(default_factory=FtSensorDriftCfg)
    ft_sensor_impulses: FtSensorImpulseCfg = field(default_factory=FtSensorImpulseCfg)
    ft_sensor_dynamics: FtSensorDynamicsCfg = field(default_factory=FtSensorDynamicsCfg)
    admittance: AdmittanceDRCfg = field(default_factory=AdmittanceDRCfg)
    object_physics: ObjectPhysicsDRCfg = field(default_factory=ObjectPhysicsDRCfg)
    object_color: ObjectColorCfg = field(default_factory=ObjectColorCfg)
    goal_pose_error: GoalPoseErrorCfg = field(default_factory=GoalPoseErrorCfg)
