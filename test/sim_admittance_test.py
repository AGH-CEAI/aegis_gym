import math

import pytest
import torch as th

from aegis_gym.config import ConfigManager as cm
from aegis_gym.config.types import RobotCfg
from aegis_gym.envs.manipulator.base_manipulator import BaseManipulator
from aegis_gym.envs.manipulator.sim.sim_admittance import (
    AdmittanceParams,
    ArmChainParams,
    SimAdmittance,
    SimArmChain,
)


def _identity_quat(n: int) -> th.Tensor:
    q = th.zeros((n, 4), dtype=th.float32)
    q[:, 0] = 1.0
    return q


def test_step_reference_enforces_step_accel_and_offset_limits():
    params = AdmittanceParams(
        max_step_lin=0.008,
        max_offset_lin=0.03,
        max_step_change_lin=0.0032,  # 2.0 m/s^2 at 25 Hz
    )
    adm = SimAdmittance(num_envs=1, device=th.device("cpu"), params=params)
    meas_pos = th.zeros((1, 3))
    meas_quat = _identity_quat(1)
    adm.activate(meas_pos, meas_quat, th.zeros((1, 3)))

    req = th.tensor([[0.010, 0.0, 0.0]])
    zero_rot = th.zeros((1, 3))

    # Ramp from rest: 3.2 mm -> 6.4 mm -> 8.0 mm
    step_norms = []
    for _ in range(3):
        clipped, dp, _ = adm.step_reference(req, zero_rot, meas_pos, meas_quat)
        assert bool(clipped[0])
        step_norms.append(float(dp[0, 0]))
    assert step_norms == pytest.approx([0.0032, 0.0064, 0.008], abs=1e-6)

    # Hold measured pose fixed (blocked contact): reference must saturate at max_offset_lin = 30 mm
    for _ in range(10):
        adm.step_reference(req, zero_rot, meas_pos, meas_quat)
    assert float(adm.ref_pos[0, 0]) == pytest.approx(0.03, abs=1e-6)


def test_step_spring_converges_to_static_deflection_per_env():
    params = AdmittanceParams(
        mass=5.0,
        stiffness=500.0,
        damping_ratio=1.0,
        filter_coefficient=1.0,  # bypass filter to test exact steady-state F / K
        max_spring_offset=0.05,
        humble_spring=False,
    )
    adm = SimAdmittance(num_envs=2, device=th.device("cpu"), params=params)
    adm.activate(th.zeros((2, 3)), _identity_quat(2), th.zeros((2, 3)))

    # Set distinct per-env stiffnesses (400 N/m and 800 N/m) via DR API
    adm.set_dynamics(
        mass=th.tensor([5.0, 5.0]),
        stiffness=th.tensor([400.0, 800.0]),
        damping_ratio=th.tensor([1.0, 1.0]),
    )
    force = th.tensor([[8.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    for _ in range(60):  # 2.4 s >> settling time
        adm.step_spring(
            force,
            dt=0.04,
            tracking_error=th.tensor([[-0.005, 0.0, 0.0], [-0.005, 0.0, 0.0]]),
        )

    # With humble_spring=False, tracking_error does not bias the spring; steady offset = F / K
    assert adm.offset[:, 0].tolist() == pytest.approx(
        [8.0 / 400.0, 8.0 / 800.0], abs=1e-4
    )

    adm.reset_nominal_dynamics()
    assert adm.stiffness[:, 0].tolist() == pytest.approx([500.0, 500.0])
    assert adm.damping[:, 0].tolist() == pytest.approx(
        [params.damping, params.damping], rel=1e-5
    )


def test_step_spring_anti_windup_clamps_offset_and_outward_velocity():
    params = AdmittanceParams(
        mass=5.0,
        stiffness=500.0,
        damping_ratio=1.0,
        filter_coefficient=1.0,
        max_spring_offset=0.02,
        humble_spring=False,
    )
    adm = SimAdmittance(num_envs=1, device=th.device("cpu"), params=params)
    adm.activate(th.zeros((1, 3)), _identity_quat(1), th.zeros((1, 3)))

    # Huge constant force pushes offset to saturation (20 mm)
    big_force = th.tensor([[100.0, 0.0, 0.0]])
    for _ in range(25):
        adm.step_spring(big_force, dt=0.04)

    assert float(adm.offset[0, 0]) == pytest.approx(0.02, abs=1e-6)
    assert float(adm.offset_vel[0, 0]) <= 1e-6


class _DummyManipulator(BaseManipulator):
    def __init__(self, num_envs: int = 2):
        super().__init__(device=th.device("cpu"))
        self._num_envs = num_envs
        # Downward TCP orientation [0, 1, 0, 0] (WXYZ)
        self._tcp_quat = th.tensor([[0.0, 1.0, 0.0, 0.0]]).repeat(num_envs, 1)
        self._wrench = th.zeros((num_envs, 6))

    def shutdown(self) -> None: ...
    def read_state(self) -> None: ...
    def set_joints_pd_gains(self, kp_gain=None, kv_gain=None) -> None: ...
    def ctrl_apply_vel_action(
        self, action, open_gripper=None, envs_idx=None
    ) -> None: ...
    def ctrl_apply_delta_pose_action(self, delta, open_gripper=None, envs_idx=None): ...
    def ctrl_apply_joints_diff_action(self, joints_diff, envs_idx=None) -> None: ...
    def ctrl_go_to_goal(self, goal_pose, open_gripper=None, envs_idx=None) -> None: ...
    def ctrl_reset_to_pose(self, pose, open_gripper=None, envs_idx=None) -> None: ...
    def ctrl_go_to_home(self, envs_idx=None) -> None: ...
    def ctrl_go_to_joints(self, joints, envs_idx=None) -> None: ...
    def ctrl_gripper_open(self, envs_idx=None) -> None: ...
    def ctrl_gripper_close(self, envs_idx=None) -> None: ...
    def get_n_dofs(self) -> int:
        return 6

    def get_joints_positions(self) -> th.Tensor:
        return th.zeros((self._num_envs, 6))

    def get_joints_velocities(self) -> th.Tensor:
        return th.zeros((self._num_envs, 6))

    def get_joints_efforts(self) -> th.Tensor:
        return th.zeros((self._num_envs, 6))

    def get_ft_wrench(self) -> th.Tensor:
        return self._wrench

    def set_ft_bias(self) -> None: ...
    def clear_ft_bias(self) -> None: ...
    def is_ft_biased(self) -> bool:
        return True

    def get_tcp_pose(self) -> th.Tensor:
        return th.cat([th.zeros((self._num_envs, 3)), self._tcp_quat], dim=-1)

    def get_tcp_reference(self) -> th.Tensor:
        return self.get_tcp_pose()

    def get_base_pose(self) -> th.Tensor:
        return th.zeros((self._num_envs, 7))

    def get_gripper_width(self) -> th.Tensor:
        return th.zeros((self._num_envs, 1))

    def get_camera_image(self, camera, modality=None) -> th.Tensor:
        return th.zeros((self._num_envs, 3, 4, 4))

    def get_all_cameras_images(self, modality=None):
        return {}


def test_note_ft_bias_pose_masked_keeps_compensated_wrench_zero():
    manip = _DummyManipulator(num_envs=2)
    manip.set_ft_payload(mass=1.3591, com=[0.0, 0.0, 0.0591])

    # Partial tare on env 0 only (as `_tare_envs(starting)` does on entering admittance mode)
    mask = th.tensor([True, False])
    manip.note_ft_bias_pose(mask=mask)

    comp = manip.get_ft_wrench_compensated()
    assert comp[0].abs().max().item() == pytest.approx(0.0, abs=1e-5)

    # Rotate env 1 by 90 deg about X and tare env 1 only; env 0's bias pose must stay intact
    c = math.cos(math.pi / 4)
    manip._tcp_quat[1] = th.tensor([c, c, 0.0, 0.0])
    manip.note_ft_bias_pose(mask=th.tensor([False, True]))
    comp2 = manip.get_ft_wrench_compensated()
    assert comp2[0].abs().max().item() == pytest.approx(0.0, abs=1e-5)
    assert comp2[1].abs().max().item() == pytest.approx(0.0, abs=1e-5)


def test_new_admittance_and_dr_config_defaults():
    cm._global_cfg = None
    try:
        cm.setup_config(argv=[""])
        cfg = cm.get_config()
        assert cfg.robot_cfg.admittance_substeps == 2
        assert cfg.robot_cfg.admittance_humble_spring is False
        assert cfg.robot_cfg.admittance_tracking_lag_s == pytest.approx(0.055)
        assert cfg.robot_cfg.admittance_arm_chain is True
        assert cfg.dr_cfg.admittance.enabled is False
        assert cfg.dr_cfg.ft_sensor_dynamics.enabled is False
        assert cfg.dr_cfg.object_physics.enabled is False
    finally:
        cm._global_cfg = None


def test_robot_configs_stored_before_the_arm_chain_keep_the_lag_model():
    robot = cm._get_default_config_dict()["robot"]
    del robot["admittance_arm_chain"]

    assert RobotCfg.from_dict(robot).admittance_arm_chain is False


def _arm_chain(num_envs: int = 1, **overrides) -> tuple[SimAdmittance, SimArmChain]:
    admittance = SimAdmittance(num_envs, th.device("cpu"), AdmittanceParams())
    params = {
        "delay_s": 0.02,
        "bandwidth": 158.0,
        "damping_ratio": 1.21,
        "tool_mass": 1.106,
        "observation_delay_s": 0.0247,
        "joint_damping": 5.0,
    } | overrides
    chain = SimArmChain(admittance, ArmChainParams(**params), policy_dt=0.04)
    chain.start(th.zeros(num_envs, 3), th.ones(num_envs, dtype=th.bool))
    return admittance, chain


def _run(chain: SimArmChain, steps, force: float = 0.0, extra_delay_s: float = 0.0):
    """The x positions after each policy step of the reference moving by `steps` [m]."""
    num_envs = chain.pos.shape[0]
    ref, positions = th.zeros(num_envs, 3), []
    push = th.tensor([[force, 0.0, 0.0]]).expand(num_envs, -1)
    for dx in steps:
        dp = th.tensor([[dx, 0.0, 0.0]]).expand(num_envs, -1)
        for i in range(2):
            chain.integrate(
                0.02 * i, 0.02, ref, dp, push, th.full((num_envs, 1), extra_delay_s)
            )
        chain.finish_segment(dp)
        ref = ref + dp
        positions.append(chain.pos[:, 0].clone())
    return th.stack(positions)


def test_arm_chain_settles_at_the_spring_deflection():
    _, chain = _arm_chain()

    positions = _run(chain, [0.0] * 100, force=5.0)

    assert positions[-1].item() == pytest.approx(5.0 / 500.0, rel=1e-2)


def test_arm_chain_overshoots_a_stopped_reference_and_returns():
    _, chain = _arm_chain()

    positions = _run(chain, [0.008] * 25 + [0.0] * 60)

    assert positions[24:].max().item() > 25 * 0.008 + 0.002
    assert positions[-1].item() == pytest.approx(25 * 0.008, abs=1e-4)


def test_arm_chain_integrates_the_tracking_lag_away():
    ref = th.arange(1, 41) * 0.008

    lag = ref - _run(_arm_chain()[1], [0.008] * 40)[:, 0]

    assert lag[1] > 0.005
    assert abs(lag[-1]) < 0.0055 and lag[-1] < lag[1]


def test_arm_chain_extra_delay_starts_later():
    first = [
        _run(_arm_chain()[1], [0.008] * 2, extra_delay_s=d)[-1].item()
        for d in (0.0, 0.01)
    ]

    assert first[1] < first[0]


def test_arm_chain_start_resets_only_the_masked_envs():
    _, chain = _arm_chain(num_envs=2)
    _run(chain, [0.008] * 5)
    moved = chain.pos.clone()

    chain.start(th.zeros(2, 3), th.tensor([True, False]))

    assert chain.pos[0].abs().max() == 0.0 and chain.vel[0].abs().max() == 0.0
    assert th.equal(chain.pos[1], moved[1])
