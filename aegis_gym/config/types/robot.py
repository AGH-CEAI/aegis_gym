from dataclasses import dataclass
from typing import Literal

from .base_cfg import BaseCfg


@dataclass(slots=True)
class RobotCfg(BaseCfg):
    ee_link_name: str
    gripper_link_names: list[str]
    default_arm_dof: list[float]
    default_gripper_dof: list[float]
    ik_method: Literal["gs_ikv", "dls_ikv"]
    urdf_id_cell: str
    urdf_id_cell_collision: str
    urdf_id_cell_no_leds: str
    urdf_id_cell_no_leds_collision: str
    urdf_id_no_cell: str

    ft_payload_mass: float | None
    ft_payload_com: list[float] | None

    # A1 reference limits; must match the gRPC server launch arguments of the same name
    admittance_max_step_lin: float = 0.004  # [m] per policy step
    admittance_max_offset_lin: float = 0.02  # [m]
    admittance_max_accel_lin: float = 0.0  # [m/s^2], 0 = off

    # Simulated admittance controller parameters (aegis_control/config/controllers/admittance.yaml)
    admittance_mass: float = 5.0  # [kg]
    admittance_stiffness: float = 500.0  # [N/m]
    admittance_damping_ratio: float = 1.0
    admittance_filter_coefficient: float = 0.1
    # Command lag behind the reference along its velocity [s]; accounts for PD velocity feedforward
    # so the effective TCP tracking lag matches the ~43.6 ms measured on the real UR5e at 0.2 m/s.
    admittance_tracking_lag_s: float = 0.055
    # Whether to feed clamped tracking error back into the spring (ROS 2 Humble quirk); off by default
    # so the lag model is not cancelled by a saturated free-space spring offset.
    admittance_humble_spring: bool = False
    # Clamp of the tracking error fed back with `admittance_humble_spring` [m]. The error reaches
    # ~10 mm at 0.2 m/s: 0.005 saturates, 0.010 with the spring on reproduces the free motion of 81
    # recorded robot episodes within 1.1 mm RMS (5.2 mm with the spring off).
    admittance_max_tracking_error: float = 0.005
    # The admittance chain identified on 81 recorded robot episodes, in place of the tracking lag and
    # `admittance_humble_spring` (see `SimArmChain`); the defaults below are the identified values.
    admittance_arm_chain: bool = False
    admittance_joint_damping: float = 5.0  # [1/s], `joint_damping` of admittance.yaml
    admittance_arm_delay_s: float = 0.0200
    admittance_arm_bandwidth: float = 158.0  # [rad/s]
    admittance_arm_damping_ratio: float = 1.21
    admittance_tool_mass: float = 1.106  # [kg], felt by the admittance as -m a
    # The motion of the reference that the observed state has seen since the step was sent [s]
    admittance_observation_delay_s: float = 0.0247
    # Number of coupled admittance + physics substeps per policy step (must divide policy_dt / ctrl_dt)
    admittance_substeps: int = 2
