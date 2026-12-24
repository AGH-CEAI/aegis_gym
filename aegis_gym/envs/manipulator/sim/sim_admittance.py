"""
Batched model of the real A1 admittance chain, advanced once per policy step.

Real chain: gRPC StepTCP -> reference limiter (aegis_grpc `AdmittanceReference`) -> JTC segment ->
`admittance_controller` (filtered F/T, M x'' + D x' + K x = F on the translation axes) -> UR.
As in ROS 2 Humble's `admittance_rule_impl.hpp`, the spring displacement x is FK(measured joints)
- FK(reference), i.e. the integrated offset plus the arm's tracking error, so the controller also
integrates the tracking lag (`humble_spring`; anti-windup by clamping that error and the offset).
Here the limiter is reproduced exactly; the spring is integrated in substeps over the policy step
with the force held from the step start (Genesis exposes no per-substep hook), which stands in for
part of the real loop delay. The defaults are the values deployed on the robot:
`aegis_control/config/controllers/admittance.yaml` and `aegis_grpc/launch/start_server.launch.py`.
"""

import math
from dataclasses import dataclass

import torch as th

from aegis_gym.aux.geom import (
    quat_to_rotvec_error,
    rotvec_to_quat,
    transform_quat_by_quat,
)


@dataclass(frozen=True)
class AdmittanceParams:
    mass: float = 5.0  # [kg]
    stiffness: float = 500.0  # [N/m]
    damping_ratio: float = 1.0
    filter_coefficient: float = (
        0.1  # exponential filter of the wrench, per controller cycle
    )
    controller_dt: float = 0.002  # [s] controller_manager period
    integration_dt: float = 0.004  # [s] substep of the spring integration
    max_step_lin: float = 0.004  # [m] per call
    max_step_rot: float = 0.02  # [rad] per call
    max_offset_lin: float = 0.02  # [m] reference to measured pose
    max_offset_rot: float = 0.1  # [rad]
    # Max change of the translation step between calls (max_accel * dt^2) [m]; None = off.
    max_step_change_lin: float | None = None
    # Spring displacement from the measured pose, as the Humble controller computes it.
    humble_spring: bool = True
    # Anti-windup: a blocked arm (contact, joint limit) must not grow the offset without bound.
    max_tracking_error: float = 0.005  # [m] of the error entering the spring
    max_spring_offset: float = 0.02  # [m], the reference limiter's max_offset_lin
    # "Dark energy": an empirical term for what the model does not explain. Without `humble_spring`
    # (tool inertia in the F/T + the plain M/D/K) ~4/5 of the real overshoot was missing; fitted then
    # on a1_square_payload.csv (2026-11-04) as 0.050 s / 0.18 s: after a velocity change the target
    # keeps this much of the previous velocity, fading with this time constant. 0 switches it off.
    velocity_memory_s: float = 0.0  # [s]
    velocity_memory_fade_s: float = 0.18  # [s]

    @property
    def damping(self) -> float:
        return 2.0 * self.damping_ratio * math.sqrt(self.mass * self.stiffness)


def _clip_norm(v: th.Tensor, max_norm: float) -> tuple[th.Tensor, th.Tensor]:
    norm = th.linalg.vector_norm(v, dim=-1, keepdim=True)
    over = norm > max_norm
    scale = th.where(over, max_norm / th.clamp(norm, min=1e-12), 1.0)
    return v * scale, over.squeeze(-1)


class SimAdmittance:
    def __init__(
        self, num_envs: int, device: th.device, params: AdmittanceParams | None = None
    ):
        self.params = params or AdmittanceParams()
        self.active = th.zeros(num_envs, dtype=th.bool, device=device)
        self.ref_pos = th.zeros(num_envs, 3, device=device)
        self.ref_quat = th.zeros(num_envs, 4, device=device)
        self.ref_quat[:, 0] = 1.0
        self.offset = th.zeros(num_envs, 3, device=device)
        self.offset_vel = th.zeros(num_envs, 3, device=device)
        self.force = th.zeros(num_envs, 3, device=device)
        self.vel_memory = th.zeros(num_envs, 3, device=device)
        self.last_step = th.zeros(num_envs, 3, device=device)
        self.mass = th.full((num_envs, 1), self.params.mass, device=device)
        self.stiffness = th.full((num_envs, 1), self.params.stiffness, device=device)
        self.damping = th.full((num_envs, 1), self.params.damping, device=device)

    def set_dynamics(
        self,
        mass: th.Tensor,
        stiffness: th.Tensor,
        damping_ratio: th.Tensor,
        envs_idx: th.Tensor | None = None,
    ) -> None:
        """Sets per-env spring mass [kg], stiffness [N/m], and damping ratio (for DR)."""
        m = mass.reshape(-1, 1).to(dtype=self.mass.dtype, device=self.mass.device)
        k = stiffness.reshape(-1, 1).to(
            dtype=self.stiffness.dtype, device=self.stiffness.device
        )
        zeta = damping_ratio.reshape(-1, 1).to(
            dtype=self.damping.dtype, device=self.damping.device
        )
        d = 2.0 * zeta * th.sqrt(th.clamp(m * k, min=1e-12))
        if envs_idx is None:
            self.mass[:] = m
            self.stiffness[:] = k
            self.damping[:] = d
        else:
            self.mass[envs_idx] = m
            self.stiffness[envs_idx] = k
            self.damping[envs_idx] = d

    def reset_nominal_dynamics(self) -> None:
        self.mass.fill_(self.params.mass)
        self.stiffness.fill_(self.params.stiffness)
        self.damping.fill_(self.params.damping)

    def deactivate(self, envs_idx: th.Tensor | None = None) -> None:
        if envs_idx is None:
            self.active[:] = False
        else:
            self.active[envs_idx] = False

    def activate(
        self, meas_pos: th.Tensor, meas_quat: th.Tensor, force: th.Tensor
    ) -> None:
        """Starts the inactive envs at the measured pose with a relaxed spring, like Enable on the robot."""
        new = ~self.active
        if not bool(new.any()):
            return
        self.ref_pos[new] = meas_pos[new]
        self.ref_quat[new] = meas_quat[new]
        self.offset[new] = 0.0
        self.offset_vel[new] = 0.0
        self.force[new] = force[new]
        self.vel_memory[new] = 0.0
        self.last_step[new] = 0.0
        self.active[new] = True

    def step_reference(
        self,
        translation: th.Tensor,
        rotation: th.Tensor,
        meas_pos: th.Tensor,
        meas_quat: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        """`AdmittanceReference::Step`: rate and acceleration limit, integrate from the previous
        reference, bound the offset from the measured pose. Returns (clipped [N], applied translation, rotation)."""
        p = self.params
        dp, clipped_lin = _clip_norm(translation, p.max_step_lin)
        dr, clipped_rot = _clip_norm(rotation, p.max_step_rot)
        clipped = clipped_lin | clipped_rot
        if p.max_step_change_lin is not None:
            change, clipped_acc = _clip_norm(dp - self.last_step, p.max_step_change_lin)
            dp = self.last_step + change
            clipped = clipped | clipped_acc

        pos = self.ref_pos + dp
        quat = transform_quat_by_quat(rotvec_to_quat(dr), self.ref_quat)

        lin_offset, clipped_off = _clip_norm(pos - meas_pos, p.max_offset_lin)
        pos = meas_pos + lin_offset
        rot_offset, clipped_rot_off = _clip_norm(
            quat_to_rotvec_error(quat, meas_quat), p.max_offset_rot
        )
        quat = th.where(
            clipped_rot_off.unsqueeze(-1),
            transform_quat_by_quat(rotvec_to_quat(rot_offset), meas_quat),
            quat,
        )
        clipped = clipped | clipped_off | clipped_rot_off

        applied_dp = pos - self.ref_pos
        applied_dr = quat_to_rotvec_error(quat, self.ref_quat)
        self.last_step = applied_dp
        self.ref_pos = pos
        self.ref_quat = quat
        return clipped, applied_dp, applied_dr

    def step_spring(
        self, force: th.Tensor, dt: float, tracking_error: th.Tensor | None = None
    ) -> None:
        """Integrates the translational spring over `dt` with `force` [N, 3] (world) held constant.

        `tracking_error` [N, 3] is measured minus commanded TCP position at the step start; with
        `humble_spring` it is added to the offset to form the spring displacement, held over the step.
        """
        p = self.params
        n_sub = max(1, round(dt / p.integration_dt))
        h = dt / n_sub
        alpha = 1.0 - (1.0 - p.filter_coefficient) ** (h / p.controller_dt)
        error = th.zeros_like(self.offset)
        if p.humble_spring and tracking_error is not None:
            error, _ = _clip_norm(tracking_error, p.max_tracking_error)
        for _ in range(n_sub):
            self.force = self.force + alpha * (force - self.force)
            displacement = self.offset + error
            acc = (
                self.force
                - self.damping * self.offset_vel
                - self.stiffness * displacement
            ) / self.mass
            self.offset_vel = self.offset_vel + h * acc
            self.offset = self.offset + h * self.offset_vel
            self._limit_offset()

    def _limit_offset(self) -> None:
        """Clamps the offset and removes the outward velocity (back-calculation anti-windup)."""
        self.offset, clamped = _clip_norm(self.offset, self.params.max_spring_offset)
        if not bool(clamped.any()):
            return
        direction = self.offset / th.clamp(
            th.linalg.vector_norm(self.offset, dim=-1, keepdim=True), min=1e-12
        )
        outward = th.clamp((self.offset_vel * direction).sum(-1, keepdim=True), min=0.0)
        self.offset_vel = th.where(
            clamped.unsqueeze(-1),
            self.offset_vel - outward * direction,
            self.offset_vel,
        )

    def step_velocity_memory(self, lin_vel: th.Tensor, dt: float) -> th.Tensor:
        """Translation [N, 3] added to the target: the empirical "dark energy" term (see the params).

        Most likely origin: Humble's admittance spring position is FK(measured joints) - FK(reference),
        so the controller integrates the UR's own tracking error on top of the tool's inertial load;
        every velocity change of the reference then deflects the arm along the old velocity (start:
        extra lag, stop: overshoot). The tool inertia alone, now in the simulated F/T, gives ~1/5.
        """
        p = self.params
        offset = p.velocity_memory_s * (self.vel_memory - lin_vel)
        self.vel_memory = self.vel_memory + (
            1.0 - math.exp(-dt / p.velocity_memory_fade_s)
        ) * (lin_vel - self.vel_memory)
        return offset

    def target_pos(self) -> th.Tensor:
        return self.ref_pos + self.offset


@dataclass(frozen=True)
class ArmChainParams:
    delay_s: float
    bandwidth: float  # [rad/s]
    damping_ratio: float
    tool_mass: float  # [kg]
    observation_delay_s: float
    joint_damping: float  # [1/s]


class SimArmChain:
    """
    The admittance spring closed over the arm's own response, integrated at the controller rate:

        reference segment -> M o'' + (D + M joint_damping) o' + K (p - ref) = F -> command ref + o
        -> the arm (a delay and a second-order response) -> the measured position p

    F is the contact force plus the load of the tool, -m p''. As in ROS 2 Humble the spring acts
    on the measured position, so it integrates the tracking error; that makes the arm overshoot.
    Fitted to 67 recorded episodes of the robot; replaying their actions open loop for 15 s the simulated
    TCP stays within 0.50 mm RMS (0.49 mm in the 14 episodes of a held-out session, 5.1 mm with the
    tracking lag model). Free motion only: the response in contact follows from the same K, D and M.
    """

    _PD_STEP_S = 0.004  # the physics step of the PD
    _PD_ACC_ERROR_S2 = 4.3e-5  # position error of the simulated arm per acceleration

    def __init__(
        self,
        admittance: SimAdmittance,
        params: ArmChainParams,
        policy_dt: float,
        max_extra_delay_s: float = 0.05,
    ):
        self._adm = admittance
        self._p = params
        self._policy_dt = policy_dt
        self._h = admittance.params.controller_dt
        num_envs, device = admittance.offset.shape[0], admittance.offset.device
        self.pos = th.zeros(num_envs, 3, device=device)
        self.vel = th.zeros(num_envs, 3, device=device)
        self._acc = th.zeros(num_envs, 3, device=device)
        length = math.ceil((params.delay_s + max_extra_delay_s) / self._h) + 2
        self._commands = th.zeros(num_envs, length, 3, device=device)  # newest first
        self._last_dp = th.zeros(num_envs, 3, device=device)

    def start(self, pos: th.Tensor, mask: th.Tensor) -> None:
        """The arm at rest at `pos` [num_envs, 3] in the envs of `mask` [num_envs]."""
        self.pos[mask] = pos[mask]
        self.vel[mask] = 0.0
        self._acc[mask] = 0.0
        self._commands[mask] = pos[mask].unsqueeze(1)
        self._last_dp[mask] = 0.0

    def position_target(self, hold_s: float) -> th.Tensor:
        """
        [num_envs, 3] the position target that brings the simulated arm to `pos` after `hold_s`. The PD
        with the velocity feedforward passes a held target halfway through the hold.
        """
        return (
            self.pos
            - 0.5 * (hold_s + self._PD_STEP_S) * self.vel
            - self._PD_ACC_ERROR_S2 * self._acc
        )

    def finish_segment(self, applied_dp: th.Tensor) -> None:
        self._last_dp = applied_dp.clone()

    def integrate(
        self,
        start_s: float,
        duration_s: float,
        prev_ref: th.Tensor,
        applied_dp: th.Tensor,
        contact_force: th.Tensor,
        extra_delay_s: th.Tensor,
    ) -> None:
        """
        Advances the chain over `duration_s` from `start_s` of the policy step, whose reference moves
        from `prev_ref` by `applied_dp`, all [num_envs, 3]; `extra_delay_s` [num_envs, 1].
        """
        adm, p, h = self._adm, self._p, self._h
        alpha = adm.params.filter_coefficient
        delay = ((p.delay_s + extra_delay_s) / h).clamp(
            min=0.0, max=self._commands.shape[1] - 2
        )
        newer = delay.floor()
        weight = delay - newer
        newer = newer.long().unsqueeze(-1).expand(-1, -1, 3)
        # the step's end is the observation, so its beginning still belongs to the last segment
        start_s = start_s + p.observation_delay_s - self._policy_dt
        for i in range(round(duration_s / h)):
            share = (start_s + i * h) / self._policy_dt
            ref = prev_ref + share * (applied_dp if share >= 0.0 else self._last_dp)
            force = contact_force - p.tool_mass * self._acc
            adm.force = adm.force + alpha * (force - adm.force)
            offset_acc = (
                adm.force
                - adm.damping * adm.offset_vel
                - adm.stiffness * (self.pos - ref)
            ) / adm.mass - p.joint_damping * adm.offset_vel
            adm.offset_vel = adm.offset_vel + h * offset_acc
            adm.offset = adm.offset + h * adm.offset_vel
            adm._limit_offset()

            self._commands = th.cat(
                [(ref + adm.offset).unsqueeze(1), self._commands[:, :-1]], dim=1
            )
            command = (1.0 - weight) * self._commands.gather(1, newer).squeeze(
                1
            ) + weight * self._commands.gather(1, newer + 1).squeeze(1)
            self._acc = (
                p.bandwidth**2 * (command - self.pos)
                - 2.0 * p.damping_ratio * p.bandwidth * self.vel
            )
            self.vel = self.vel + h * self._acc
            self.pos = self.pos + h * self.vel
