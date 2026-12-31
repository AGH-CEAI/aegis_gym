import asyncio
import atexit
import threading
from concurrent.futures import Future
from typing import Any, Optional

import torch as th
from tensordict import TensorDict

from aegis_gym.aux.logging import get_logger

logger = get_logger(__name__)

try:
    from aegis_grpc_client import (
        AegisJointIndex,
        AegisJointName,
        AegisRobotClient,
        ModalityGroup,
        StateModality,
    )
    from aegis_grpc_client import CameraName as RosGrpcCameraName
except ImportError:
    logger.error(
        "Failed to import aegis_grpc_client. "
        "Double check if you have installed the `aegis_grpc_client` and `proto_aegis_grpc` packages."
    )
    raise

from typing_extensions import Self

from aegis_gym.config.types import CameraName, RobotCfg

from ..base_manipulator import BaseManipulator, CameraModality

# Kinematic order, which is what this project uses everywhere for arm joints
# (`RobotCfg.default_arm_dof`, the Genesis DOF order). Neither `AegisJointName` nor the
# /joint_states topic is in this order, so anything crossing the bridge is paired by
# name rather than by position.
_ARM_JOINT_NAMES = (
    AegisJointName.SHOULDER_PAN_JOINT,
    AegisJointName.SHOULDER_LIFT_JOINT,
    AegisJointName.ELBOW_JOINT,
    AegisJointName.WRIST_1_JOINT,
    AegisJointName.WRIST_2_JOINT,
    AegisJointName.WRIST_3_JOINT,
)


class PoseTransformUtils:
    @staticmethod
    def quat_xyzw_to_wxyz(quat: th.Tensor) -> th.Tensor:
        return th.roll(quat, 1, dims=-1)

    @staticmethod
    def quat_wxyz_to_xyzw(quat: th.Tensor) -> th.Tensor:
        return th.roll(quat, -1, dims=-1)


class RosGrpcManipulator(BaseManipulator):
    _instance: Optional["RosGrpcManipulator"] = None

    def __new__(cls, *args, **kwargs) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        num_envs: int,
        robot_cfg: RobotCfg,
        policy_dt: float,
        disable_cameras: bool = False,
        device: th.device | None = None,
        server_address: str = "127.0.0.1:50051",
    ):
        self.logger = get_logger("GraspEnvROS/ManipulatorROS")
        if hasattr(self, "_initialized") and self._initialized:
            return

        super().__init__(device=device)

        self._num_envs = num_envs
        self._cfg_robot = robot_cfg
        self._policy_dt = policy_dt
        self._disable_cameras = disable_cameras

        self.pt = PoseTransformUtils()

        self._cam_map = {
            CameraName.CAMERA_SCENE: RosGrpcCameraName.CAMERA_SCENE,
            # The gRPC server streams one static camera: for a policy with the front camera start the
            # server with the front camera's topic in `topic_camera_scene`
            CameraName.CAMERA_FRONT: RosGrpcCameraName.CAMERA_SCENE,
            CameraName.CAMERA_TOOL_LEFT: RosGrpcCameraName.CAMERA_TOOL_LEFT,
            CameraName.CAMERA_TOOL_RIGHT: RosGrpcCameraName.CAMERA_TOOL_RIGHT,
        }

        def_dofs = robot_cfg.default_arm_dof
        self.dof_home_dict = {
            AegisJointName.SHOULDER_PAN_JOINT: def_dofs[0],
            AegisJointName.SHOULDER_LIFT_JOINT: def_dofs[1],
            AegisJointName.ELBOW_JOINT: def_dofs[2],
            AegisJointName.WRIST_1_JOINT: def_dofs[3],
            AegisJointName.WRIST_2_JOINT: def_dofs[4],
            AegisJointName.WRIST_3_JOINT: def_dofs[5],
        }

        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._loop_thread.start()

        self._robot_client = AegisRobotClient(server_address=server_address)
        self._run_coro(self._robot_client.connect())

        self._ft_bias_active = False
        self.set_ft_payload(robot_cfg.ft_payload_mass, robot_cfg.ft_payload_com)

        self._gripper_last_action = False  # Forcing first opening
        self.ctrl_gripper_open()

        try:
            self._run_coro(self._robot_client.servo_disable())
        except RuntimeError:
            pass
        self._servo_enabled = False
        # A previous run may have left the arm in the admittance chain; Disable is idempotent.
        self._admittance_enabled = True
        self._admittance_reference: th.Tensor | None = None
        self._admittance_disable()

        # Prepare initial observation
        self._state: TensorDict | None = None
        self._vision: TensorDict | None = None
        self.read_state()

        # shutdown() will be called at interpreter exit
        atexit.register(self.shutdown)
        self._initialized = True
        self.logger.info("Finalized initialization")

    def _run_loop(self) -> None:
        """Run the event loop forever in a background thread."""
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run_coro(self, coro) -> Any:
        """
        Schedule a coroutine on the persistent loop and block until done.
        Safe to call from the main (sync) thread.
        """
        future: Future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()  # blocks until complete

    def _servo_enable(self) -> None:
        if self._servo_enabled:
            return
        self._admittance_disable()
        self._run_coro(self._robot_client.servo_enable())
        self._servo_enabled = True
        self.logger.info("Servo enabled")

    def _servo_disable(self) -> None:
        if not self._servo_enabled:
            return
        self._run_coro(self._robot_client.servo_disable())
        self._servo_enabled = False
        self.logger.info("Servo disabled")

    def _admittance_enable(self) -> None:
        """Tares the F/T sensor (chain still off, so no jump) and switches to admittance."""
        if self._admittance_enabled:
            return
        self._servo_disable()
        success, msg = self._run_coro(self._robot_client.wrench_bias_set())
        if not success:
            raise RuntimeError(f"Failed to tare before enabling admittance: {msg}")
        self._ft_bias_active = True
        self.read_state()
        self.note_ft_bias_pose()
        success, msg = self._run_coro(self._robot_client.admittance_enable())
        if not success:
            raise RuntimeError(f"Failed to enable the admittance chain: {msg}")
        self._admittance_enabled = True
        self.logger.info("Admittance enabled")

    def _admittance_disable(self) -> None:
        """Blocks for the server's settle time while the reference relaxes onto the measured pose."""
        if not self._admittance_enabled:
            return
        success, msg = self._run_coro(self._robot_client.admittance_disable())
        if not success:
            raise RuntimeError(f"Failed to disable the admittance chain: {msg}")
        self._admittance_enabled = False
        self._admittance_reference = None
        self.logger.info("Admittance disabled")

    def shutdown(self) -> None:
        """
        Explicitly clean up gRPC connection and event loop.
        Should be called before program exit or when done with the robot.
        """
        # Only clean up once
        if hasattr(self, "_cleaned_up") and self._cleaned_up:
            return

        try:
            self._run_coro(self._robot_client.servo_disable())
        except RuntimeError:
            pass

        try:
            self._admittance_disable()
        except RuntimeError as e:
            self.logger.error(f"Error disabling admittance: {e}")

        try:
            # Disconnect gRPC client
            if hasattr(self, "_robot_client") and self._robot_client.is_connected:
                self._run_coro(self._robot_client.disconnect())
        except RuntimeError as e:
            self.logger.error(f"Error disconnecting robot client: {e}")

        try:
            # Stop the event loop
            if hasattr(self, "_loop") and self._loop.is_running():
                self._loop.call_soon_threadsafe(self._loop.stop)

            # Wait for thread to finish
            if hasattr(self, "_loop_thread") and self._loop_thread.is_alive():
                self._loop_thread.join(timeout=5.0)
                if self._loop_thread.is_alive():
                    self.logger.warning("Event loop thread did not stop within timeout")
        except RuntimeError as e:
            self.logger.error(f"Error stopping event loop: {e}")
        finally:
            # Close the loop
            if hasattr(self, "_loop") and not self._loop.is_closed():
                self._loop.close()

        self._cleaned_up = True

    def read_state(self) -> None:
        states = self._run_coro(self._robot_client.get_all())
        self._state = TensorDict(
            {
                k: th.from_numpy(v)
                .to(device=self.device, dtype=th.float32)
                .unsqueeze(dim=0)
                for k, v in states[ModalityGroup.STATE].items()
            },
            device=self.device,
        )
        # The gRPC bridge sends uint8 BGR frames as (3, H, W).
        # The policy is trained on simulator frames, which are float32 RGB in [0, 1].
        if not self._disable_cameras:
            self._vision = TensorDict(
                {
                    k: th.from_numpy(v[[2, 1, 0], :, :])
                    .to(device=self.device, dtype=th.float32)
                    .div_(255.0)
                    .unsqueeze(dim=0)
                    for k, v in states[ModalityGroup.VISION].items()
                },
                device=self.device,
            )
        else:
            self._vision = None
        # In Genesis project, every quaterion is assumed to be in WXYZ, where in ROS it is XYZW
        self._state[StateModality.POSE][:, 3:] = self.pt.quat_xyzw_to_wxyz(
            self._state[StateModality.POSE][:, 3:]
        )

    def set_joints_pd_gains(
        self,
        kp_gain: th.Tensor | None = None,
        kv_gain: th.Tensor | None = None,
    ) -> None:
        raise NotImplementedError(
            "Setting PD gains is not supported for the ROS<->gRPC bridge."
        )

    def ctrl_apply_vel_action(
        self,
        action: th.Tensor,
        open_gripper: bool | None = None,
        envs_idx: th.Tensor | None = None,
    ) -> None:
        self._servo_enable()
        # Control only one real robot
        action_target = action.squeeze(dim=0).cpu().numpy()

        self._run_coro(
            self._robot_client.servo_tcp(
                linear=action_target[:3],
                angular=action_target[3:6],
            )
        )

        if open_gripper is None:
            return
        elif open_gripper:
            self.ctrl_gripper_open()
        else:
            self.ctrl_gripper_close()

    def ctrl_apply_delta_pose_action(
        self,
        delta: th.Tensor,
        open_gripper: bool | None = None,
        envs_idx: th.Tensor | None = None,
    ) -> th.Tensor:
        self._admittance_enable()
        delta_np = delta.reshape(-1).detach().cpu().numpy()

        success, msg, clipped, reference = self._run_coro(
            self._robot_client.admittance_step(
                translation=delta_np[:3], rotation=delta_np[3:6]
            )
        )
        if not success:
            self.logger.warning(f"Admittance step rejected: {msg}")
        reference = th.from_numpy(reference).to(dtype=th.float32, device=self.device)
        reference[3:] = self.pt.quat_xyzw_to_wxyz(reference[3:])
        self._admittance_reference = reference.unsqueeze(dim=0)

        if open_gripper is not None:
            if open_gripper:
                self.ctrl_gripper_open()
            else:
                self.ctrl_gripper_close()

        return th.tensor([clipped or not success], dtype=th.bool, device=self.device)

    def ctrl_apply_joints_diff_action(
        self, joints_diff: th.Tensor, envs_idx: th.Tensor | None = None
    ) -> None:
        raise NotImplementedError

    def ctrl_go_to_goal(
        self,
        goal_pose: th.Tensor,
        open_gripper: bool | None = None,
        envs_idx: th.Tensor | None = None,
    ) -> None:
        self._servo_disable()
        self._admittance_disable()

        goal_pose = goal_pose.squeeze(dim=0).clone()
        goal_pose[3:] = self.pt.quat_wxyz_to_xyzw(goal_pose[3:])

        target_pos_np = goal_pose[:3].detach().cpu().numpy()
        target_ori_np = goal_pose[3:7].detach().cpu().numpy()

        success, msg = self._run_coro(
            self._robot_client.goto_pose(
                position=target_pos_np,
                orientation=target_ori_np,
            )
        )
        if not success:
            raise RuntimeError(
                f"The planner did not accept the TCP goal {goal_pose.tolist()}: {msg}"
            )

        if open_gripper is None:
            return
        elif open_gripper:
            self.ctrl_gripper_open()
        else:
            self.ctrl_gripper_close()

    def ctrl_reset_to_pose(
        self,
        pose: th.Tensor,
        open_gripper: bool | None = None,
        envs_idx: th.Tensor | None = None,
    ) -> None:
        self.ctrl_go_to_goal(goal_pose=pose.clone(), open_gripper=open_gripper)

    def ctrl_go_to_home(self, envs_idx: th.Tensor | None = None) -> None:
        self._servo_disable()
        self._admittance_disable()
        self._run_coro(
            self._robot_client.goto_joints(
                names=tuple(self.dof_home_dict.keys()),
                positions=tuple(self.dof_home_dict.values()),
            )
        )

    def ctrl_go_to_joints(
        self, joints: th.Tensor, envs_idx: th.Tensor | None = None
    ) -> None:
        joints = joints.reshape(-1)
        if joints.numel() != len(_ARM_JOINT_NAMES):
            raise ValueError(
                f"Expected {len(_ARM_JOINT_NAMES)} arm joint positions, "
                f"got {joints.numel()}"
            )

        self._servo_disable()
        self._admittance_disable()
        # Paired by name rather than by position: the bridge's joint enum is not in
        # kinematic order, and neither is the /joint_states topic.
        success, msg = self._run_coro(
            self._robot_client.goto_joints(
                names=_ARM_JOINT_NAMES,
                positions=tuple(joints.detach().cpu().tolist()),
            )
        )
        if not success:
            raise RuntimeError(
                f"The planner did not accept the joint goal {joints.tolist()}: {msg}"
            )

    def ctrl_gripper_open(self, envs_idx: th.Tensor | None = None) -> None:
        if self._gripper_last_action:
            return
        self._run_coro(self._robot_client.gripper_open())
        self._gripper_last_action = True

    def ctrl_gripper_close(self, envs_idx: th.Tensor | None = None) -> None:
        if not self._gripper_last_action:
            return
        self._run_coro(self._robot_client.gripper_close())
        self._gripper_last_action = False

    def get_n_dofs(self) -> int:
        # TODO(issue#111) get it dynamcilly (for instance, from the shape of the joints)
        return 7

    def get_joints_positions(self) -> th.Tensor:
        if self._state is None:
            raise ValueError("Call read_state() to initialize values")
        return self._state[StateModality.JOINTS][:, :, 0]

    def get_joints_velocities(self) -> th.Tensor:
        if self._state is None:
            raise ValueError("Call read_state() to initialize values")
        return self._state[StateModality.JOINTS][:, :, 1]

    def get_joints_efforts(self) -> th.Tensor:
        if self._state is None:
            raise ValueError("Call read_state() to initialize values")
        return self._state[StateModality.JOINTS][:, :, 2]

    def get_ft_wrench(self) -> th.Tensor:
        """The F/T sensor measurement as the bridge reports it.

        Nothing is computed here: the robot owns the sensor, applies its own tare when
        one is set, and this only hands the value on. `read_state()` refreshes it.
        """
        if self._state is None:
            raise ValueError("Call read_state() to initialize values")
        return self._state[StateModality.WRENCH]

    def set_ft_bias(self) -> None:
        """Tares the sensor in hardware, through the bridge (`wrench_bias_set`).

        Leaves admittance mode first: with the chain active the tare would be a step in the
        measured force, and the arm would jump by dF / stiffness.
        """
        self._admittance_disable()
        success, msg = self._run_coro(self._robot_client.wrench_bias_set())
        if not success:
            raise RuntimeError(f"Failed to set the F/T sensor bias: {msg}")
        self._ft_bias_active = True
        self.read_state()  # so the next getter sees the tared measurement
        self.note_ft_bias_pose()
        self.logger.info("F/T sensor tared in hardware")

    def clear_ft_bias(self) -> None:
        """Clears the tare in hardware, through the bridge (`wrench_bias_clear`)."""
        self._admittance_disable()
        success, msg = self._run_coro(self._robot_client.wrench_bias_clear())
        if not success:
            raise RuntimeError(f"Failed to clear the F/T sensor bias: {msg}")
        self._ft_bias_active = False
        self._ft_gravity_at_bias = None
        self.read_state()
        self.logger.info("F/T sensor bias cleared in hardware")

    def is_ft_biased(self) -> bool:
        return self._ft_bias_active

    def get_tcp_pose(self) -> th.Tensor:
        if self._state is None:
            raise ValueError("Call read_state() to initialize values")
        return self._state[StateModality.POSE]

    def get_tcp_reference(self) -> th.Tensor:
        if self._admittance_reference is None:
            return self.get_tcp_pose()
        return self._admittance_reference

    def get_base_pose(self) -> th.Tensor:
        return th.tensor([0, 0, 0, 1, 0, 0, 0], dtype=th.float32, device=self.device)

    def get_gripper_width(self) -> th.Tensor:
        idx = AegisJointIndex.ROBOTIQ_HANDE_LEFT_FINGER_JOINT.value
        result = self.get_joints_positions()[0, idx] * 2
        return result.unsqueeze(dim=0)

    def get_camera_image(
        self, camera: CameraName, modality: CameraModality = CameraModality.RGB
    ) -> th.Tensor:
        """
        Returns image tensor for the given camera and modality:
            - RGB: [num_envs, 3, H, W], dtype float32, values in [0, 1]
        """
        if self._vision is None:
            raise ValueError("Vision disabled.")

        match modality:
            case CameraModality.RGB:
                return self._vision[self._cam_map[camera]]
            case _:
                raise ValueError(
                    f"Not supported modality: {modality} ({modality.name})."
                )

    def get_all_cameras_images(
        self, modality: CameraModality = CameraModality.RGB
    ) -> TensorDict:
        return self._vision
