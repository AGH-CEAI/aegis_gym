from abc import ABC, abstractmethod

import torch as th
from tensordict import TensorDict

from aegis_gym.aux.geom import transform_by_quat
from aegis_gym.config.types import CameraModality, CameraName


class BaseManipulator(ABC):
    """
    Interface for interacting with the robotic arm, both in real and simulated worlds.
    Note:
        The `envs_idx` parameter is meaningful only in simulation (multi-environment).
        Real robot implementations should accept it for interface compatibility but may
        ignore it or assert it is None.
    """

    GRAVITY_WORLD = (0.0, 0.0, -9.81)

    def __init__(self, device: th.device | None = None):
        self.device: th.device = device or th.device("cpu")
        self._ft_payload_mass: th.Tensor | None = None
        self._ft_payload_com: th.Tensor | None = None
        self._ft_gravity_at_bias: th.Tensor | None = None

    @abstractmethod
    def shutdown(self) -> None:
        """
        Terminate the connection with the Manipulator(s).
        """
        ...

    @abstractmethod
    def read_state(self) -> None:
        """
        Update the internal state.
        This should be called after each step, before collecting a new observation for the policy.
        Without the call, the data provided by the getters will be old.
        """
        ...

    @abstractmethod
    def set_joints_pd_gains(
        self,
        kp_gain: th.Tensor | None = None,
        kv_gain: th.Tensor | None = None,
    ) -> None:
        """Simulation only: Sets the gains from [0..1]. Accepts sizes [n_dofs]."""
        ...

    @abstractmethod
    def ctrl_apply_vel_action(
        self,
        action: th.Tensor,
        open_gripper: bool | None = None,
        envs_idx: th.Tensor | None = None,
    ) -> None:
        """
        Apply the action (velocity servoing) to the robot.

        Args:
            action: [num_envs, 6] tensor containing target end-effector velocities
                    [vx, vy, vz, wx, wy, wz] where v is linear and w is angular velocity
            open_gripper: Optional bool to control gripper state
        """
        ...

    @abstractmethod
    def ctrl_apply_delta_pose_action(
        self,
        delta: th.Tensor,
        open_gripper: bool | None = None,
        envs_idx: th.Tensor | None = None,
    ) -> th.Tensor:
        """
        Move the compliant (admittance) TCP reference by a displacement.

        The reference is integrated from the previous reference, not from the measured pose,
        so contact deflects the arm like a spring instead of being absorbed. Each call is
        limited per step and in its distance from the measured pose (force ceiling
        ~ stiffness * max offset). The first call tares the F/T sensor and switches the arm
        into admittance mode, so it must come in free space (a contact force at that moment
        would become the zero); any MoveIt motion or F/T tare leaves the mode.

        Args:
            delta: [num_envs, 6] tensor [dx, dy, dz, rx, ry, rz] in the world frame, where d is
                   translation in metres and r is a rotation vector (axis * angle) in radians.
                   Physical units: scaling a normalised policy action is the caller's job.
            open_gripper: Optional bool to control gripper state

        Returns:
            [num_envs] bool tensor, True where the step was limited (clipped) or rejected.
        """
        ...

    @abstractmethod
    def ctrl_apply_joints_diff_action(
        self, joints_diff: th.Tensor, envs_idx: th.Tensor | None = None
    ) -> None:
        """
        Apply the action (joints difference) to the robot.

        Args:
            joints_diff: [num_envs, n_dofs] tensor containing relative joints positions w.r.t. current joints positions.
        """
        ...

    @abstractmethod
    def ctrl_go_to_goal(
        self,
        goal_pose: th.Tensor,
        open_gripper: bool | None = None,
        envs_idx: th.Tensor | None = None,
    ) -> None:
        """
        Apply the goal_pose (position target) to the robot.

        Args:
            goal_pose:  [num_envs, 7] tensor containing target end-effector pose
                        [x, y, z, qw, qx, qy, qz] where x,y,z represent position and q prefix represent orientation quaterion.
            open_gripper: Optional bool to control gripper state
        """
        ...

    @abstractmethod
    def ctrl_reset_to_pose(
        self,
        pose: th.Tensor,
        open_gripper: bool | None = None,
        envs_idx: th.Tensor | None = None,
    ) -> None:
        """
        Place the end-effector at the `pose` as a part of the episode reset.
        In simulation the joints are set instantly (IK solution), a real robot executes a blocking motion.

        Args:
            pose:   [len(envs_idx), 7] tensor containing target end-effector pose
                    [x, y, z, qw, qx, qy, qz].
            open_gripper: Optional bool to control gripper state
        """
        ...

    @abstractmethod
    def ctrl_go_to_home(self, envs_idx: th.Tensor | None = None) -> None:
        """Move to the home joint configuration."""
        ...

    @abstractmethod
    def ctrl_go_to_joints(
        self, joints: th.Tensor, envs_idx: th.Tensor | None = None
    ) -> None:
        """Move to an absolute arm joint configuration.

        Args:
            joints: [num_envs, 6] or [6] target joint positions in radians, ordered
                    [shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3].

        Unlike `ctrl_go_to_goal` this asks for nothing to be solved: the configuration
        is stated outright, so there is no IK or planning that can pick a different
        branch in simulation than on the robot. The gripper is left as it is.
        """
        ...

    @abstractmethod
    def ctrl_gripper_open(self, envs_idx: th.Tensor | None = None) -> None:
        """Open the gripper to its maximum width."""
        ...

    @abstractmethod
    def ctrl_gripper_close(self, envs_idx: th.Tensor | None = None) -> None:
        """Close the gripper to its minimum width."""
        ...

    @abstractmethod
    def get_n_dofs(self) -> int:
        """Returns the number of controllable degrees of freedom."""
        ...

    @abstractmethod
    def get_joints_positions(self) -> th.Tensor:
        """Returns [num_envs, n_dofs] joint positions in radians."""
        ...

    @abstractmethod
    def get_joints_velocities(self) -> th.Tensor:
        """Returns [num_envs, n_dofs] joint velocities in rad/s."""
        ...

    @abstractmethod
    def get_joints_efforts(self) -> th.Tensor:
        """Returns [num_envs, n_dofs] joint efforts in Nm."""
        ...

    @abstractmethod
    def get_ft_wrench(self) -> th.Tensor:
        """Returns [num_envs, 6] wrench in the F/T sensor link as [fx, fy, fz, tx, ty, tz]
        in Newtons and Newton-metre.

        This is the measurement, with the bias already applied when one is set. On the
        real robot it is exactly what the sensor reports over the bridge -- nothing is
        modelled or corrected on this side. Simulation has to synthesise the same
        quantity, and whatever it needs to do so stays private to that backend.
        """
        ...

    @abstractmethod
    def set_ft_bias(self) -> None:
        """Tares the sensor, so `get_ft_wrench()` reports change from this moment on.
        Call it in a known, settled pose -- normally the home configuration with no
        payload -- so the bias absorbs the tool's own weight.

        The real robot tares in hardware; simulation subtracts the offset itself. Neither
        reports the offset back through this interface: ask the backend if it has one.
        """
        ...

    @abstractmethod
    def clear_ft_bias(self) -> None:
        """Drops the bias, so `get_ft_wrench()` reports untared measurements again."""
        ...

    @abstractmethod
    def is_ft_biased(self) -> bool:
        """Whether a tare is currently applied."""
        ...

    def set_ft_payload(self, mass: float | None, com: list[float] | None) -> None:
        """Registers the payload hanging past the sensor, as measured by
        `scripts/ft_sensor/calibration.py` (kg, and metres in the sensor frame).

        Passing None for the mass clears it, which disables `get_ft_wrench_gravity()`.
        """
        if mass is None:
            self._ft_payload_mass = None
            self._ft_payload_com = None
            return
        if com is None:
            raise ValueError("A payload mass needs a centre of mass to go with it.")
        self._ft_payload_mass = th.tensor(mass, dtype=th.float32, device=self.device)
        self._ft_payload_com = th.tensor([com], dtype=th.float32, device=self.device)

    def get_ft_wrench_gravity(self) -> th.Tensor | None:
        if self._ft_payload_mass is None:
            return None

        quat = self.get_tcp_orientation()  # the sensor's output frame; see the docs
        gravity = th.tensor(
            self.GRAVITY_WORLD, dtype=th.float32, device=self.device
        ).expand(quat.shape[0], 3)
        quat_conj = quat * th.tensor(
            [1.0, -1.0, -1.0, -1.0], device=quat.device, dtype=quat.dtype
        )
        force = transform_by_quat(self._ft_payload_mass * gravity, quat_conj)
        com = self._ft_payload_com.expand_as(force)
        return th.cat([force, th.linalg.cross(com, force, dim=-1)], dim=-1)

    def note_ft_bias_pose(self, mask: th.Tensor | None = None) -> None:
        """Records the payload's weight at the moment of taring.

        When `mask` ([num_envs] bool) is given, updates only the masked environments so per-env
        tares (e.g. entering admittance mode after a partial reset) stay aligned with
        `get_ft_wrench_compensated()`.
        """
        gravity = self.get_ft_wrench_gravity()
        if gravity is None:
            return
        if mask is None:
            self._ft_gravity_at_bias = gravity.detach().clone()
            return
        if self._ft_gravity_at_bias is None:
            self._ft_gravity_at_bias = gravity.detach().clone()
        else:
            self._ft_gravity_at_bias[mask] = gravity[mask].detach()

    def get_ft_wrench_compensated(self) -> th.Tensor:
        """The measurement with the payload's weight modelled out, [num_envs, 6]."""
        wrench = self.get_ft_wrench()
        gravity = self.get_ft_wrench_gravity()
        if gravity is None:
            return wrench
        if self._ft_gravity_at_bias is not None:
            gravity = gravity - self._ft_gravity_at_bias
        return wrench - gravity

    @abstractmethod
    def get_tcp_pose(self) -> th.Tensor:
        """
        Get TCP pose as [n_envs, 7], where 7 values: [x, y, z, qw, qx, qy, qz].
        """
        ...

    @abstractmethod
    def get_tcp_reference(self) -> th.Tensor:
        """
        The admittance TCP reference as [n_envs, 7]: [x, y, z, qw, qx, qy, qz], i.e. where
        `ctrl_apply_delta_pose_action` has commanded the arm, after the limits. The measured pose
        trails it by the loop delay and by the spring deflection under contact, so the policy can
        tell its own command from the reaction. Outside admittance mode it is the measured pose.
        """
        ...

    def get_tcp_position(self) -> th.Tensor:
        return self.get_tcp_pose()[:, :3]

    def get_tcp_orientation(self) -> th.Tensor:
        return self.get_tcp_pose()[:, 3:]

    @abstractmethod
    def get_base_pose(self) -> th.Tensor:
        """Returns [num_envs, 7] robot base pose as [x, y, z, qw, qx, qy, qz]."""
        ...

    @abstractmethod
    def get_gripper_width(self) -> th.Tensor:
        """Returns [num_envs, 1] gripper width in meters."""
        ...

    @abstractmethod
    def get_camera_image(
        self, camera: CameraName, modality: CameraModality = CameraModality.RGB
    ) -> th.Tensor:
        """
        Returns image tensor for the given camera and modality:
            - RGB:   [num_envs, 3, H, W], dtype float32, values in [0, 1]
            - RGBD:  [num_envs, 4, H, W], dtype float32, depth in meters
            - DEPTH: [num_envs, 1, H, W], dtype float32, values in meters
        """
        ...

    @abstractmethod
    def get_all_cameras_images(
        self, modality: CameraModality = CameraModality.RGB
    ) -> TensorDict:
        """Returns TensorDict (with `CameraID` keys) of all images (with specified `modality`)."""
        ...
