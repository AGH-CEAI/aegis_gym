import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch as th
import trimesh
from tensordict import TensorDict

from aegis_gym.aux.action_squash import ACTION_SQUASH_MODES, squash_actions
from aegis_gym.aux.geom import (
    check_points_in_polygon,
    planar_pose,
    quat_to_rotvec_error,
    quat_to_z_euler,
    quat_to_zrot,
    transform_by_quat,
)
from aegis_gym.aux.logging import get_logger
from aegis_gym.aux.rand import rand_uniform
from aegis_gym.config.types import CameraName, ExpConfig
from aegis_gym.envs.base_env import BaseEnv, Modality, ResetReturn, StepReturn
from aegis_gym.envs.manipulator import BaseManipulator
from aegis_gym.envs.objects import BaseMesh, BaseURDF, ObjectProperties, ObjectType
from aegis_gym.envs.obs_history import ObsHistory

from .registry import register_env
from .scene import BaseScene


@register_env("push_t")
class PushTEnv(BaseEnv):
    DEFAULT_MODALITIES = frozenset({Modality.TCP_POSE, Modality.OBJECT_POSE})
    # the task must be solved within 15 s (2026-11-09; was 30 s)
    DEFAULT_EPISODE_LENGTH_S = 15.0
    PREVIEW_CAMERA_POSE = ((0.95, 0.0, 1.25), (0.47, 0.0, 0.0))

    _ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "push_t"
    _TEE_STL_PATH = _ASSETS_DIR / "T_shape.stl"
    _TEE_URDF_PATH = _ASSETS_DIR / "T_shape.urdf"
    _SPAWN_CLEARANCE = 0.02
    _GOAL_MARKER_Z_SCALE = 0.0025
    _GOAL_MARKER_LIFT = 1e-3
    _TEE_DIMS = (0.2, 0.2, 0.04)
    # footprint of the tee in its frame as boxes (center xy, half size xy), see T_shape.urdf
    _TEE_FOOTPRINT_BOXES = (
        ((0.0, 0.0), (0.1, 0.025)),  # crossbar
        ((0.0, -0.1), (0.025, 0.075)),  # stem
    )
    # the tee origin dropped this much below the table top means it fell off
    _TEE_FALL_Z = 0.02
    # planar TCP velocity [vx, vy]; height and orientation are held by the env
    _ACTION_DIM = 2
    control = "velocity"  # `env_specific_dict["control"]`
    observe_reference = False
    observe_force = False

    _obs_histories: tuple[ObsHistory, ...] = ()

    def __init__(self, scene: BaseScene, cfg: ExpConfig):
        super().__init__(scene=scene, cfg=cfg)
        self._extract_config()
        self._observation_fns = {
            Modality.TCP_POSE: self._observe_tcp_pose,
            Modality.OBJECT_POSE: self._observe_object_pose,
            Modality.CAMERA_SCENE_RGB: self._observe_camera_scene,
            Modality.CAMERA_TOOL_LEFT_RGB: self._observe_camera_tool_left,
            Modality.CAMERA_TOOL_RIGHT_RGB: self._observe_camera_tool_right,
        }

        self._setup_scene(cfg=cfg)
        self._scene.build()
        self.manipulator: BaseManipulator = self._scene.get_manipulator()
        # the sim only: the real tee is what it is
        if self.tee_color is not None and hasattr(self._scene, "enable_object_masks"):
            self._scene.enable_object_masks(
                self.object._obj.idx,
                nominal_color=self.tee_color,
                render_color=self.tee_render_color,
            )

        self._build_tee_canonical_mask(mesh_path=str(self._TEE_STL_PATH))
        self._build_tee_footprint_moments()
        self._validate_tcp_workspace()

        self._init_reward_functions()
        self._init_buffers()
        self._build_goal_transform()
        self.reset()

    def _extract_config(self) -> None:
        # TODO(issue##117) redesign the whole camera preview system
        self.show_cameras_gui = self._cfg_env.visualize_camera
        self.show_cell = self._cfg_env.visualize_cell

        self.num_obs = self._cfg_env.num_obs
        self.num_privileged_obs = None
        self.num_actions = self._ACTION_DIM
        if self._cfg_env.num_actions != self._ACTION_DIM:
            get_logger("PushTEnv").warning(
                f"Ignoring `num_actions={self._cfg_env.num_actions}`: "
                f"the push_t env uses planar XY actions (num_actions={self._ACTION_DIM})."
            )
        self.image_width = self._cfg_env.image_resolution[0]
        self.image_height = self._cfg_env.image_resolution[1]
        self.rgb_image_shape = (3, self.image_height, self.image_width)
        self.cameras_setup = self._cfg_env.cameras_setup
        self.table_size = self._cfg_env.table_size
        self.workbench_size = self._cfg_env.workbench_size
        self.table_top_z = self.table_size[2] - self.workbench_size[2]
        # table top in XY, placed next to the workbench as in the scene
        self.table_x = (
            self.workbench_size[0] / 2,
            self.workbench_size[0] / 2 + self.table_size[0],
        )
        self.table_y = (-self.table_size[1] / 2, self.table_size[1] / 2)

        self.ctrl_dt = self._cfg_env.ctrl_dt
        self.policy_dt = self._cfg_env.policy_dt
        self.sim_substeps = math.ceil(self._cfg_env.policy_dt / self._cfg_env.ctrl_dt)
        self.max_episode_length = math.ceil(
            self._cfg_env.episode_length_s / self.policy_dt
        )

        self.max_linear_speed = self._cfg_env.action_max_linear_speed
        self.max_angular_speed = self._cfg_env.action_max_angular_speed

        # the defaults under the given entries: a config stored before a key existed still works
        env_dict = self.get_default_env_specific_dict() | dict(
            self._cfg_env.env_specific_dict
        )

        self.reward_scales = env_dict["reward_scales"]
        self.tee_contact_productive = env_dict["tee_contact_productive"]
        self.action_l2_near_m = env_dict["action_l2_near_m"]
        self.action_l2_far_m = env_dict["action_l2_far_m"]
        self.action_squash = env_dict["action_squash"]
        self.action_squash_beta = float(env_dict["action_squash_beta"])
        if self.action_squash not in ACTION_SQUASH_MODES:
            raise ValueError(
                f"Unknown action_squash `{self.action_squash}`; use one of {ACTION_SQUASH_MODES}."
            )
        self.track_tee_contact = env_dict["log_tee_contact"] or any(
            self.reward_scales.get(name, 0.0) != 0.0
            for name in (
                "tee_contact",
                "tee_contact_break",
                "tee_contact_streak",
                "tee_contact_dwell",
            )
        )
        self.tee_contact_streak_steps = env_dict["tee_contact_streak_steps"]
        self.tee_contact_dwell_steps = env_dict["tee_contact_dwell_steps"]
        self.tee_contact_gap_steps = env_dict["tee_contact_gap_steps"]
        self.tee_contact_gap_m = env_dict["tee_contact_gap_m"]

        self.success_thresh = env_dict["success_intersection_thresh"]
        self.pose_dist_scale = env_dict["pose_dist_scale"]
        self.tee_friction = env_dict["friction"]
        self.goal_offset_xy = list(env_dict["goal_offset"])
        self.goal_z_rot = math.radians(env_dict["goal_z_rot_deg"])
        goal_rand = env_dict["goal_randomization"]
        self.goal_rand_enabled = goal_rand["enabled"]
        self.goal_rand_x = list(goal_rand["x_range"])
        self.goal_rand_y = list(goal_rand["y_range"])
        self.goal_rand_z_rot = [math.radians(a) for a in goal_rand["z_rot_range_deg"]]
        self.goal_table_margin = goal_rand["table_margin"]
        self.spawnbox_xlength = env_dict["spawnbox_xlength"]
        self.spawnbox_ylength = env_dict["spawnbox_ylength"]
        self.spawnbox_xoffset = env_dict["spawnbox_xoffset"]
        self.spawnbox_yoffset = env_dict["spawnbox_yoffset"]
        self.mask_resolution = env_dict["mask_resolution"]
        self.mask_half_width = env_dict["mask_half_width"]
        self.tcp_height = (
            self.table_top_z + env_dict["tcp_height_ratio"] * self._TEE_DIMS[2]
        )
        self.tcp_start_xy = list(env_dict["tcp_start_xy"])
        tcp_start_rand = env_dict["tcp_start_randomization"]
        self.tcp_start_rand_prob = tcp_start_rand["prob"]
        self.tcp_start_rand_x = list(tcp_start_rand["x_range"])
        self.tcp_start_rand_y = list(tcp_start_rand["y_range"])
        self.tcp_start_rand_min_tee_dist = tcp_start_rand["min_tee_dist"]
        self.tcp_quat = list(env_dict["tcp_quat"])
        self.tcp_hold_z_gain = env_dict["tcp_hold_z_gain"]
        self.tcp_hold_rot_gain = env_dict["tcp_hold_rot_gain"]
        self.tcp_workspace_x = list(env_dict["tcp_workspace_x"])
        self.tcp_workspace_y = list(env_dict["tcp_workspace_y"])
        self.terminate_on_success = env_dict["terminate_on_success"]
        self.success_hold_steps = round(env_dict["success_hold_s"] / self.policy_dt)
        self.control = env_dict["control"]
        if self.control not in ("velocity", "admittance"):
            raise ValueError(
                f"Unknown push_t control `{self.control}`; use `velocity` or `admittance`."
            )
        self.observe_reference = (
            self.control == "admittance" and env_dict["observe_reference"]
        )
        self.observe_force = env_dict["observe_force"]
        self.force_obs_scale = env_dict["force_obs_scale"]
        self._force_history = ObsHistory(
            env_dict["force_obs_history"], ema=env_dict["force_obs_ema"]
        )
        self._action_history = ObsHistory(
            env_dict["action_obs_history"], start_from_zero=True
        )
        self._obs_histories = (self._force_history, self._action_history)
        self.tee_render_color = tuple(env_dict["tee_render_color"])
        tee_color = env_dict["tee_color"]
        self.tee_color = tuple(tee_color) if tee_color is not None else None

    @classmethod
    def get_default_env_specific_dict(cls) -> dict:
        return {
            "reward_scales": {
                # rewards the decrease of the pose distance
                "pose_progress": 10.0,
                # squashed pose distance, rewards being close (also when idle)
                "pose_alignment": 0.0,
                # rewards the decrease of the TCP distance to the tee footprint
                "tcp_approach": 1.0,
                # one-off bonus when the tee reaches the goal
                "success_bonus": 10.0,
                # with `success_hold_s`: the change of the held share of that time, +1 in total for a complete
                # hold, all of it lost when the tee leaves the goal (a potential: no gain from coming back)
                "goal_hold": 0.0,
                # ||a_t||^2 of the policy's (clipped) actions while the tee is at the goal: a negative scale
                # brakes the robot there
                "goal_action_l2": 0.0,
                # ||a_t - a_t-1||^2 of the policy's (clipped) actions, an episode's first step excluded; a
                # negative scale penalizes chattering, bang-bang actions (CAPS-like temporal smoothness)
                "action_rate": 0.0,
                # the robot touching the tee (`tee_contact`, any physics substep of the policy step), while the
                # tee isn't at the goal: a positive scale rewards keeping the contact while pushing
                "tee_contact": 0.0,
                # the contact of the last step lost in this one (an episode's first step excluded): a negative
                # scale penalizes the touch-and-retreat "kiting"
                "tee_contact_break": 0.0,
                # ||a_t||^2 of the policy's (clipped) actions near the tee (see `action_l2_near_m`): a negative scale
                # is an L2 control cost, the time-optimal bang-bang pushing becomes a continuous feedback law there
                "action_l2": 0.0,
                # continuous pushing: min(k, `tee_contact_streak_steps`) / `tee_contact_streak_steps` for the k-th
                # uninterrupted contact step, paid only in the steps the tee gets closer to the goal (and isn't at it);
                # a positive scale rewards sustained pushing over touch-and-retreat
                "tee_contact_streak": 0.0,
                # contact hysteresis: at each change of the (filtered) contact state, max(0, 1 - n / K) for the n steps
                # of the segment that ends (contact or no contact), K `tee_contact_dwell_steps`; a negative scale
                # penalizes the short touches and the short retreats alike, neutral to the time in contact
                "tee_contact_dwell": 0.0,
            },
            "tee_contact_streak_steps": 10,
            "tee_contact_dwell_steps": 10,
            # the contact kept through gaps of up to `tee_contact_gap_steps` raw no-contact steps while the TCP stays
            # within `tee_contact_gap_m` of the tee footprint (the finger sliding along an edge flickers the sim contact);
            # used by the contact rewards and metrics, 0: the raw contact
            "tee_contact_gap_steps": 0,
            "tee_contact_gap_m": 0.015,
            # the `action_l2` weight over the TCP distance to the tee footprint [m]: 1 up to `near`, linearly 0 at `far`;
            # `far` None: the whole workspace (a global control cost)
            "action_l2_near_m": 0.05,
            "action_l2_far_m": 0.10,
            # the policy's raw actions to the executed [-1, 1] ones: "clip", or "softclip" (smooth, softplus knees of
            # sharpness `action_squash_beta`); with "softclip" the BC students regress the teacher's raw actions
            "action_squash": "clip",
            "action_squash_beta": 5.0,
            # `tee_contact` paid only in the steps that bring the tee closer to the goal
            "tee_contact_productive": False,
            # the episodes' contact share and breaks in the episode metrics, also without the contact rewards
            "log_tee_contact": False,
            "success_intersection_thresh": 0.90,
            # [s] the tee has to stay at the goal this long without a break to be a success (0: reaching it is enough)
            "success_hold_s": 0.0,
            "terminate_on_success": True,
            # [m] scale of the distances in the progress rewards
            "pose_dist_scale": 0.05,
            "friction": 0.4,
            "goal_offset": [0.47, 0.0],
            "goal_z_rot_deg": 0.0,
            # per episode goal pose, sampled as [min, max] offsets from `goal_offset` and
            # `goal_z_rot_deg`; the tee spawn box stays w.r.t. the nominal goal
            "goal_randomization": {
                "enabled": False,
                "x_range": [-0.05, 0.05],
                "y_range": [-0.1, 0.1],
                "z_rot_range_deg": [-180.0, 180.0],
                # [m] the whole goal footprint stays this far inside the table top: the goal x/y
                # range is narrowed per yaw (without it, 20 % of the goals hung over the near
                # edge, by up to 7.7 cm)
                "table_margin": 0.01,
            },
            # tee origin spawn box w.r.t. the goal; with any yaw the tee stays within the TCP
            # workspace sideways and >= 4 cm away from the TCP start pose
            "spawnbox_xlength": 0.14,
            "spawnbox_ylength": 0.34,
            # -0.03 (was -0.05, 2026-11-05): the table starts at x = 0.32, so a tee with its stem
            # towards the base hung over the near edge in 14 % of the spawns (up to 7.7 cm); now 9 %
            # (up to 5.7 cm). Further out (-0.01: 5 %) the far end leaves the TCP workspace more often.
            "spawnbox_xoffset": 0.03,
            "spawnbox_yoffset": -0.17,
            "mask_resolution": 64,
            "mask_half_width": 0.15,
            # TCP height above the table as a fraction of the tee height
            "tcp_height_ratio": 0.5,
            "tcp_start_xy": [0.2, 0.0],
            # training only (not with the evaluation seeds): with this probability an episode starts
            # with the TCP at a uniform x / y in the ranges (default: around the goal) instead of
            # `tcp_start_xy`, at least `min_tee_dist` from the tee footprint (else the default start)
            # - breaks "the tool near the goal <=> the tee at the goal" of the teacher's data
            "tcp_start_randomization": {
                "prob": 0.0,
                "x_range": [0.38, 0.56],
                "y_range": [-0.1, 0.1],
                "min_tee_dist": 0.04,
            },
            # downward facing TCP (w, x, y, z), kept fixed during the episode
            "tcp_quat": [0.0, 1.0, 0.0, 0.0],
            # P gains [1/s] of holding the TCP height and orientation
            "tcp_hold_z_gain": 5.0,
            "tcp_hold_rot_gain": 5.0,
            # [min, max] TCP position; the arm can't hold the height near its reach limit
            "tcp_workspace_x": [0.15, 0.7],
            "tcp_workspace_y": [-0.35, 0.35],
            # `velocity`: TCP velocity servoing; `admittance`: compliant A1 mode, the action moves
            # the TCP reference by up to `action_max_linear_speed * policy_dt` per step
            "control": "velocity",
            # admittance only: observe the reference-to-measured TCP offset (lag + deflection)
            "observe_reference": True,
            # observe the tared F/T force in world XY; the A1 spring state that the robot exposes
            # (the internal offset is not sent over gRPC: in steady state it is F / K)
            "observe_force": False,
            # [m/N] the observed force is scaled to the static spring deflection, 1 / K of A1
            "force_obs_scale": 0.002,
            # the student's `contact_force_history`: the number of the last policy steps and the
            # low-pass filter of its samples (1: none); the arm vibrates at 1-12 Hz when it moves
            "force_obs_history": 8,
            "force_obs_ema": 1.0,
            # the student's `action_history`: the number of the last executed actions
            "action_obs_history": 3,
            # the tee's colour in the sim render; neutral grey for the tee recolouring (the image
            # augmentation's `tee_color`), which keeps the rendered shading
            "tee_render_color": [0.02, 0.02, 0.02],
            # the tee's nominal colour by recolouring (null: the render colour, no recolouring);
            # the domain randomization `object_color` draws others per episode
            "tee_color": None,
        }

    def _observe_tcp_pose(self) -> th.Tensor:
        return self.manipulator.get_tcp_pose()

    def _observe_object_pose(self) -> th.Tensor:
        return self.object.get_pose()

    def _build_state_obs_fns(self) -> dict[str, Callable[[], th.Tensor]]:
        return {
            **super()._build_state_obs_fns(),
            "reference_offset": self._observe_reference_offset,
            "contact_force": self._observe_contact_force,
            "contact_force_history": self._observe_contact_force_history,
            "action_history": self._observe_action_history,
            "tee_pose": self._observe_planar_tee_pose,
            "goal_pose": self._observe_planar_goal_pose,
            "tee_contact": self._observe_tee_contact,
        }

    def _observe_reference_offset(self) -> th.Tensor:
        """
        [N, 2] commanded minus measured TCP in XY: the loop lag plus the spring deflection under
        contact.
        """
        tcp_xy = self.get_modality_observation(Modality.TCP_POSE)[:, :2]
        return self.manipulator.get_tcp_reference()[:, :2] - tcp_xy

    def _observe_planar_tee_pose(self) -> th.Tensor:
        """[N, 4] the tee origin in the world frame, (x, y, sin yaw, cos yaw); privileged in sim."""
        pose = self.get_modality_observation(Modality.OBJECT_POSE)
        return planar_pose(pose[:, :2], quat_to_z_euler(pose[:, 3:]))

    def _observe_planar_goal_pose(self) -> th.Tensor:
        """
        [N, 4] the goal in the world frame, (x, y, sin yaw, cos yaw), with the episode's error of
        `dr.goal_pose_error`.
        """
        return planar_pose(
            self.goal_pose[:, :2] + self.goal_pose_error[:, :2],
            self.goal_yaw + self.goal_pose_error[:, 2],
        )

    def _observe_tee_contact(self) -> th.Tensor:
        """[N, 1] 1.0 while the robot touches the tee, else 0.0; privileged in sim (e.g. a label)."""
        return self.manipulator.get_contacts_with(self.object).float().unsqueeze(-1)

    def _observe_contact_force(self) -> th.Tensor:
        """
        [N, 2] the tared F/T force in the world XY, scaled to the A1 spring deflection [m] by
        `force_obs_scale`; deployable (the F/T sensor over the gRPC bridge).
        """
        sensor_quat = self.get_modality_observation(Modality.TCP_POSE)[:, 3:]
        force = transform_by_quat(self.manipulator.get_ft_wrench()[:, :3], sensor_quat)
        return force[:, :2] * self.force_obs_scale

    def _observe_contact_force_history(self) -> th.Tensor:
        """[N, 2 * force_obs_history] the last `contact_force` samples, filtered with `force_obs_ema`."""
        return self._force_history.read(self._observe_contact_force())

    def _observe_action_history(self) -> th.Tensor:
        """
        [N, 2 * action_obs_history] the last executed actions; with the force they tell the tool's
        inertial load from a contact.
        """
        return self._action_history.read(self.actions)

    def get_tee_mask(self, camera: CameraName) -> th.Tensor | None:
        """[N, H, W] bool, the tee's pixels in the last image of `camera` (with `tee_color`, the sim)."""
        get_mask = getattr(self._scene, "get_object_mask", None)
        return get_mask(camera) if get_mask is not None else None

    def _observe_camera_scene(self) -> th.Tensor:
        return self.manipulator.get_camera_image(camera=CameraName.CAMERA_SCENE)

    def _observe_camera_tool_left(self) -> th.Tensor:
        return self.manipulator.get_camera_image(camera=CameraName.CAMERA_TOOL_LEFT)

    def _observe_camera_tool_right(self) -> th.Tensor:
        return self.manipulator.get_camera_image(camera=CameraName.CAMERA_TOOL_RIGHT)

    def _setup_scene(self, cfg: ExpConfig) -> None:
        self._scene.add_manipulator(cfg=cfg.robot_cfg)

        goal_quat = (
            math.cos(self.goal_z_rot / 2),
            0.0,
            0.0,
            math.sin(self.goal_z_rot / 2),
        )
        self.goal_pose_tuple = (
            self.goal_offset_xy[0],
            self.goal_offset_xy[1],
            self.table_top_z,
            *goal_quat,
        )

        p_tee = ObjectProperties(
            dims=self._TEE_DIMS,
            pose=self.goal_pose_tuple,
            collision=True,
            fixed=False,
            color=self.tee_render_color,
            urdf_path=str(self._TEE_URDF_PATH),
            friction=self.tee_friction,
        )
        self.object: BaseURDF = self._scene.add_entity(
            entity=ObjectType.URDF, properties=p_tee
        )

        goal_marker_pose = (
            self.goal_pose_tuple[0],
            self.goal_pose_tuple[1],
            self.goal_pose_tuple[2] + self._GOAL_MARKER_LIFT,
            *self.goal_pose_tuple[3:],
        )
        p_goal_marker = ObjectProperties(
            dims=self._TEE_DIMS,
            pose=goal_marker_pose,
            collision=False,
            fixed=True,
            color=(0.8, 0.0, 0.0),
            mesh_path=str(self._TEE_STL_PATH),
            scale=(1.0, 1.0, self._GOAL_MARKER_Z_SCALE),
        )
        self._scene.add_preview_camera(*self.PREVIEW_CAMERA_POSE)
        self.goal_marker: BaseMesh = self._scene.add_entity(
            entity=ObjectType.MESH, properties=p_goal_marker
        )

    def _validate_tcp_workspace(self) -> None:
        """Warns if the goal or the tee spawn box are outside the TCP workspace (virtual fence)."""
        x0 = self.goal_offset_xy[0] + self.spawnbox_xoffset
        y0 = self.goal_offset_xy[1] + self.spawnbox_yoffset
        gx, gy = self.goal_offset_xy
        goals = [(gx, gy)]
        if self.goal_rand_enabled:
            goals = [
                (gx + dx, gy + dy) for dx in self.goal_rand_x for dy in self.goal_rand_y
            ]
        points = {
            "goal": goals,
            "tee spawn box": [
                (x0, y0),
                (x0 + self.spawnbox_xlength, y0 + self.spawnbox_ylength),
            ],
        }
        (x_min, x_max), (y_min, y_max) = self.tcp_workspace_x, self.tcp_workspace_y
        for name, pts in points.items():
            if any(not (x_min <= x <= x_max and y_min <= y <= y_max) for x, y in pts):
                get_logger("PushTEnv").warning(
                    f"The {name} lies outside of the TCP workspace "
                    f"x={self.tcp_workspace_x}, y={self.tcp_workspace_y}; it may be unreachable."
                )

    def _build_tee_canonical_mask(self, mesh_path: str) -> None:
        mesh = trimesh.load(mesh_path)
        z_mid = float(mesh.bounds[:, 2].mean())
        section = mesh.section(plane_origin=[0, 0, z_mid], plane_normal=[0, 0, 1])
        polygon = section.discrete[0][:, :2]

        radius = float(np.linalg.norm(polygon, axis=1).max())
        # widen the grid if the configured half width cannot cover the footprint
        self.mask_half_width = max(self.mask_half_width, radius * 1.15)
        res, half_width = self.mask_resolution, self.mask_half_width

        lin = (np.arange(res, dtype=np.float64) + 0.5) / res * (
            2 * half_width
        ) - half_width
        xx, yy = np.meshgrid(lin, lin, indexing="ij")
        grid_pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
        mask_np = check_points_in_polygon(grid_pts, polygon).reshape(res, res)

        self._px_per_meter = res / (2 * half_width)
        self._tee_mask = th.from_numpy(mask_np).to(device=self.device)
        self._tee_mask_flat = self._tee_mask.reshape(-1)
        self._goal_area = float(mask_np.sum())

        homo = np.stack([xx.ravel(), yy.ravel(), np.ones_like(xx.ravel())], axis=0)
        self._homo_uv = th.tensor(homo, dtype=th.float32, device=self.device)

    def _build_tee_footprint_moments(self) -> None:
        """
        Helper function for calculating rewards.
        Centroid (in the tee frame) and squared radius of gyration of the tee footprint.
        """
        areas, centers, polar = [], [], []
        for (cx, cy), (hx, hy) in self._TEE_FOOTPRINT_BOXES:
            area = 4 * hx * hy
            areas.append(area)
            centers.append((cx, cy))
            # polar moment of the box around its own center
            polar.append(area * ((2 * hx) ** 2 + (2 * hy) ** 2) / 12)
        total_area = sum(areas)
        centroid = [
            sum(a * c[i] for a, c in zip(areas, centers, strict=True)) / total_area
            for i in range(2)
        ]
        # parallel axis theorem to move the moments into the footprint centroid
        polar_centroid = sum(
            j + a * ((c[0] - centroid[0]) ** 2 + (c[1] - centroid[1]) ** 2)
            for j, a, c in zip(polar, areas, centers, strict=True)
        )
        self._tee_centroid = th.tensor(centroid, device=self.device)
        self._tee_gyration_sq = polar_centroid / total_area

    def _build_goal_transform(self, envs_idx: th.Tensor | None = None) -> None:
        """Updates the per env world -> goal frame transforms from `goal_pose`."""
        if envs_idx is None:
            self._world_to_goal_trans = th.zeros(
                self.num_envs, 3, 3, device=self.device
            )
            envs_idx = th.arange(self.num_envs, device=self.device)
        goal_pose = self.goal_pose[envs_idx]
        goal_trans = quat_to_zrot(goal_pose[:, 3:], device=self.device)
        goal_trans[:, 0:2, 2] = goal_pose[:, 0:2]
        self._world_to_goal_trans[envs_idx] = th.linalg.inv(goal_trans)

    def _init_reward_functions(self) -> None:
        # TODO(issue#141) simplify creation of the rewards_functions registry
        self.reward_functions, self.episode_sums = {}, {}
        # Scaled copy, the config dict isn't modified: under the ClearML agent it's read-only and
        # silently ignores the writes (`ProxyDictPreWrite`), which would leave the scales unscaled.
        dt = self.ctrl_dt * self.sim_substeps
        self.reward_scales = {
            name: scale * dt for name, scale in self.reward_scales.items()
        }
        for name in self.reward_scales:
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = th.zeros(
                (self.num_envs,), device=self.device, dtype=th.float32
            )

    def _init_buffers(self) -> None:
        self.episode_length_buf = th.zeros(
            (self.num_envs,), device=self.device, dtype=th.float32
        )
        self.reset_buf = th.zeros(self.num_envs, dtype=th.bool, device=self.device)
        self.goal_pose = th.tensor(
            self.goal_pose_tuple, device=self.device, dtype=th.float32
        ).repeat(self.num_envs, 1)
        self.goal_yaw = th.full(
            (self.num_envs,), self.goal_z_rot, device=self.device, dtype=th.float32
        )
        # x, y [m], yaw [rad] of the student's goal, see `dr.goal_pose_error`
        self.goal_pose_error = th.zeros(self.num_envs, 3, device=self.device)
        self.tcp_start_pose = th.tensor(
            [*self.tcp_start_xy, self.tcp_height, *self.tcp_quat],
            device=self.device,
            dtype=th.float32,
        ).repeat(self.num_envs, 1)
        self.intersection_ratio = th.zeros(
            self.num_envs, device=self.device, dtype=th.float32
        )
        self.pose_dist = th.zeros(self.num_envs, device=self.device, dtype=th.float32)
        self.last_pose_dist = th.zeros_like(self.pose_dist)
        self.tcp_dist = th.zeros_like(self.pose_dist)
        self.last_tcp_dist = th.zeros_like(self.pose_dist)
        self.success_buf = th.zeros(self.num_envs, dtype=th.bool, device=self.device)
        self.tee_off_table_buf = th.zeros_like(self.success_buf)
        self.tee_at_goal = th.zeros_like(self.success_buf)
        # the steps the tee has been at the goal without a break, and whether it was there in this episode
        self.goal_held_steps = th.zeros_like(self.pose_dist)
        self.last_goal_held_steps = th.zeros_like(self.pose_dist)
        self.goal_reached = th.zeros_like(self.success_buf)
        self.actions = th.zeros(self.num_envs, 2, device=self.device, dtype=th.float32)
        self.last_actions = th.zeros_like(self.actions)
        self.tee_contact = th.zeros_like(self.success_buf)
        self.last_tee_contact = th.zeros_like(self.success_buf)
        self.tee_contact_steps = th.zeros_like(self.pose_dist)
        self.tee_contact_breaks = th.zeros_like(self.pose_dist)
        self.tee_contact_run = th.zeros_like(self.pose_dist)
        self.tee_contact_since_raw = th.zeros_like(self.pose_dist)
        self.tee_contact_segment = th.zeros_like(self.pose_dist)
        self.tee_contact_dwell_penalty = th.zeros_like(self.pose_dist)

        self.extras = {}
        self.extras["observations"] = {}

    def _reset(self) -> ResetReturn:
        self.reset_buf[:] = True
        self.reset_idx(th.arange(self.num_envs, device=self.device))
        self._scene.update_state()
        return ResetReturn(self.get_observations(), self.extras)

    def _reset_idx_seeded(self, envs_idx: th.Tensor, seeds: Sequence[int]) -> None:
        self.reset_idx(envs_idx=envs_idx, seeds=seeds)

    def reset_idx(
        self, envs_idx: th.Tensor, seeds: Sequence[int] | None = None
    ) -> None:
        """
        Resets the `envs_idx` with a random tee pose (and goal, if randomized), or with the
        reproducible ones of the `seeds` (then without the DR).
        """
        if len(envs_idx) == 0:
            return
        for history in self._obs_histories:
            history.restart(envs_idx)
        episode_steps = self.episode_length_buf[envs_idx].clamp(min=1)
        self.episode_length_buf[envs_idx] = 0

        randomize_domain = self._is_domain_randomized() and seeds is None
        if self.goal_rand_enabled:
            self._randomize_goal(envs_idx=envs_idx, seeds=seeds)
        tee_pose = self._get_random_tee_pose(num_reset=len(envs_idx), seeds=seeds)
        self.tcp_start_pose[envs_idx] = self._sample_tcp_start_poses(
            tee_pose=tee_pose, seeded=seeds is not None
        )

        self.manipulator.ctrl_gripper_close(envs_idx)
        self.manipulator.ctrl_go_to_home(envs_idx)
        self.manipulator.ctrl_reset_to_pose(
            pose=self.tcp_start_pose[envs_idx], open_gripper=False, envs_idx=envs_idx
        )
        self.object.set_pose(pose=tee_pose, envs_idx=envs_idx)
        self.last_pose_dist[envs_idx] = self._tee_to_goal_pose_distance()[envs_idx]
        self.last_tcp_dist[envs_idx] = self._tcp_to_tee_footprint_distance()[envs_idx]

        # fill extras
        self.extras["episode"] = {
            "success_rate": self.success_buf[envs_idx].float(),
            "tee_off_table_rate": self.tee_off_table_buf[envs_idx].float(),
            "final_coverage": self.intersection_ratio[envs_idx],
            "final_pose_dist_cm": 100 * self.pose_dist[envs_idx],
        }
        if self.success_hold_steps > 0:
            self.extras["episode"]["goal_reached_rate"] = self.goal_reached[
                envs_idx
            ].float()
            self.goal_reached[envs_idx] = False
            self.goal_held_steps[envs_idx] = 0.0
            self.last_goal_held_steps[envs_idx] = 0.0
        if self.track_tee_contact:
            self.extras["episode"]["tee_contact_share"] = (
                self.tee_contact_steps[envs_idx] / episode_steps
            )
            self.extras["episode"]["tee_contact_breaks"] = self.tee_contact_breaks[
                envs_idx
            ]
            self.tee_contact_steps[envs_idx] = 0.0
            self.tee_contact_breaks[envs_idx] = 0.0
            self.tee_contact[envs_idx] = False
            self.last_tee_contact[envs_idx] = False
            self.tee_contact_run[envs_idx] = 0.0
            self.tee_contact_since_raw[envs_idx] = 0.0
            self.tee_contact_segment[envs_idx] = 0.0
            self.tee_contact_dwell_penalty[envs_idx] = 0.0
        self.success_buf[envs_idx] = False
        self.tee_off_table_buf[envs_idx] = False
        for key in self.episode_sums:
            self.extras["episode"]["rew_" + key] = (
                th.mean(self.episode_sums[key][envs_idx]).item()
                / self._cfg_env.episode_length_s
            )
            self.episode_sums[key][envs_idx] = 0.0

        self._draw_goal_pose_error(envs_idx, randomize=randomize_domain)
        if randomize_domain:
            self.apply_domain_randomization(envs_idx)

    def _draw_goal_pose_error(self, envs_idx: th.Tensor, randomize: bool) -> None:
        """The new episodes' error of the student's goal, none without `randomize` or `dr.goal_pose_error`."""
        cfg = self._cfg_dr.goal_pose_error
        if not (randomize and cfg.enabled):
            self.goal_pose_error[envs_idx] = 0.0
            return
        std = th.tensor(
            [cfg.position_std, cfg.position_std, math.radians(cfg.yaw_std_deg)],
            device=self.device,
        )
        noise = th.randn(len(envs_idx), 3, device=self.device)
        self.goal_pose_error[envs_idx] = std * noise

    def _randomize_goal(
        self, envs_idx: th.Tensor, seeds: Sequence[int] | None = None
    ) -> None:
        """Random goal pose for the `envs_idx`, reproducible on any device if `seeds` are given."""
        # The draws 0-2 are the tee pose's (`_get_random_tee_pose()`), the goal takes the next
        # ones (x, y, yaw), so the seeded tee poses stay as they were without the goal randomization.
        u = rand_uniform(
            num=len(envs_idx), num_draws=6, device=self.device, seeds=seeds
        )[:, 3:]

        def uniform(column: int, low_high: list[float]) -> th.Tensor:
            low, high = low_high
            return u[:, column] * (high - low) + low

        goal_yaw = th.remainder(
            self.goal_z_rot + uniform(2, self.goal_rand_z_rot), 2 * math.pi
        )
        extent_min, extent_max = self._tee_footprint_extent(goal_yaw)

        def on_table(column: int, axis: int, table: tuple[float, float]) -> th.Tensor:
            offset_range = (self.goal_rand_x, self.goal_rand_y)[axis]
            nominal = self.goal_offset_xy[axis]
            margin = self.goal_table_margin
            low = th.clamp(
                table[0] + margin - extent_min[:, axis], min=nominal + offset_range[0]
            )
            high = th.clamp(
                table[1] - margin - extent_max[:, axis], max=nominal + offset_range[1]
            )
            return low + u[:, column] * th.clamp(high - low, min=0.0)

        goal_x = on_table(column=0, axis=0, table=self.table_x)
        goal_y = on_table(column=1, axis=1, table=self.table_y)

        self.goal_yaw[envs_idx] = goal_yaw
        self.goal_pose[envs_idx, 0] = goal_x
        self.goal_pose[envs_idx, 1] = goal_y
        self.goal_pose[envs_idx, 3] = th.cos(goal_yaw / 2)
        self.goal_pose[envs_idx, 6] = th.sin(goal_yaw / 2)
        self._build_goal_transform(envs_idx=envs_idx)

        marker_pose = self.goal_pose[envs_idx].clone()
        marker_pose[:, 2] += self._GOAL_MARKER_LIFT
        self.goal_marker.set_pose(pose=marker_pose, envs_idx=envs_idx)

    def _get_random_tee_pose(
        self, num_reset: int, seeds: Sequence[int] | None = None
    ) -> th.Tensor:
        """Random pose for `num_reset` envs, reproducible on any device if `seeds` are given."""
        # The draws columns (x, y, yaw) define the seeded initial states (`reset_seeded()`):
        # reordering them changes the policy preview scenes (see `test/rand_test.py`).
        u = rand_uniform(num=num_reset, num_draws=3, device=self.device, seeds=seeds)
        random_x = (
            u[:, 0] * self.spawnbox_xlength
            + self.goal_offset_xy[0]
            + self.spawnbox_xoffset
        )
        random_y = (
            u[:, 1] * self.spawnbox_ylength
            + self.goal_offset_xy[1]
            + self.spawnbox_yoffset
        )
        random_z = th.ones(num_reset, device=self.device) * (
            self.table_top_z + self._SPAWN_CLEARANCE
        )
        random_pos = th.stack([random_x, random_y, random_z], dim=-1)

        random_yaw = u[:, 2] * 2 * math.pi
        random_quat = th.stack(
            [
                th.cos(random_yaw / 2),
                th.zeros(num_reset, device=self.device),
                th.zeros(num_reset, device=self.device),
                th.sin(random_yaw / 2),
            ],
            dim=-1,
        )

        return th.cat([random_pos, random_quat], dim=-1)

    def _step(self, actions: th.Tensor) -> StepReturn:
        self.episode_length_buf += 1
        for history in self._obs_histories:
            history.advance()

        actions = squash_actions(
            actions, mode=self.action_squash, beta=self.action_squash_beta
        )
        self.actions = actions
        if self.control == "admittance":
            tcp_delta = self._planar_action_to_tcp_delta(actions)
            self._scene.pre_step()
            self.manipulator.ctrl_apply_delta_pose_action(tcp_delta, open_gripper=False)
            self._scene.step()
        else:
            tcp_twist = self._planar_action_to_tcp_twist(actions)
            self._scene.pre_step()
            self.manipulator.ctrl_apply_vel_action(tcp_twist, open_gripper=False)
            self._scene.step()

        self.intersection_ratio = self._tee_projection_to_goal_intersection()
        self.tee_at_goal = self.intersection_ratio >= self.success_thresh
        self.success_buf = self._update_success()
        # copies, the buffers are cleared in place by the reset below
        self.extras["success"] = self.success_buf.clone()
        self.pose_dist = self._tee_to_goal_pose_distance()
        self.tcp_dist = self._tcp_to_tee_footprint_distance()
        # the sim only: a real robot env (e.g. a student under its teacher's config) keeps no contact
        if self.track_tee_contact and hasattr(self.manipulator, "get_contacts_with"):
            self._update_tee_contact()

        # compute reward based on task, before the reset replaces the terminal state
        reward = th.zeros(self.num_envs, device=self.device, dtype=th.float32)
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            reward += rew
            self.episode_sums[name] += rew

        self.last_pose_dist = self.pose_dist.clone()
        self.last_tcp_dist = self.tcp_dist.clone()
        if self.success_hold_steps > 0:
            self.last_goal_held_steps = self.goal_held_steps.clone()
        self.last_actions = actions.clone()
        if self.track_tee_contact:
            self.last_tee_contact = self.tee_contact.clone()

        # check env termination (Sets the self.reset_buf)
        env_reset_idx = self._is_episode_complete()
        if len(env_reset_idx) > 0:
            self.reset_idx(env_reset_idx)
            self._obs_cache_clear()

        obs = self.get_observations()
        dones = self.reset_buf
        return StepReturn(obs, reward, dones, self.extras)

    def _planar_action_to_tcp_twist(self, actions: th.Tensor) -> th.Tensor:
        """
        Expands the planar [N, 2] action into the normalized [N, 6] TCP twist.
        The Z velocity and the angular velocity come from P controllers holding
        the TCP at `tcp_height` and `tcp_quat`.
        """
        tcp_pose = self.manipulator.get_tcp_pose()
        actions = self._limit_action_to_workspace(actions, tcp_xy=tcp_pose[:, :2])
        z_err = self.tcp_height - tcp_pose[:, 2]
        rot_err = quat_to_rotvec_error(self.tcp_start_pose[:, 3:], tcp_pose[:, 3:])

        tcp_twist = th.zeros(self.num_envs, 6, device=self.device, dtype=th.float32)
        tcp_twist[:, :2] = actions
        tcp_twist[:, 2] = self.tcp_hold_z_gain * z_err / self.max_linear_speed
        tcp_twist[:, 3:] = self.tcp_hold_rot_gain * rot_err / self.max_angular_speed
        return th.clamp(tcp_twist, min=-1.0, max=1.0)

    def _planar_action_to_tcp_delta(self, actions: th.Tensor) -> th.Tensor:
        """
        Expands the planar [N, 2] action into the [N, 6] reference displacement of the admittance
        mode (metres, rotation vector). The height and orientation are held on the reference, not
        on the measured pose, so the hold doesn't push against the spring deflected by contact.
        """
        reference = self.manipulator.get_tcp_reference()
        actions = self._limit_action_to_workspace(actions, tcp_xy=reference[:, :2])
        max_lin = self.max_linear_speed * self.policy_dt
        max_ang = self.max_angular_speed * self.policy_dt
        z_err = self.tcp_height - reference[:, 2]
        rot_err = quat_to_rotvec_error(self.tcp_start_pose[:, 3:], reference[:, 3:])

        delta = th.zeros(self.num_envs, 6, device=self.device, dtype=th.float32)
        delta[:, :2] = actions * max_lin
        delta[:, 2] = th.clamp(
            self.tcp_hold_z_gain * z_err * self.policy_dt, min=-max_lin, max=max_lin
        )
        rot = self.tcp_hold_rot_gain * rot_err * self.policy_dt
        rot_norm = th.linalg.vector_norm(rot, dim=-1, keepdim=True)
        delta[:, 3:] = rot * th.clamp(max_ang / th.clamp(rot_norm, min=1e-12), max=1.0)
        return delta

    def _limit_action_to_workspace(
        self, actions: th.Tensor, tcp_xy: th.Tensor
    ) -> th.Tensor:
        """Scales down the planar action, so the TCP won't leave the workspace within the step."""
        max_step = self.max_linear_speed * self.policy_dt
        low = th.tensor(
            [self.tcp_workspace_x[0], self.tcp_workspace_y[0]], device=self.device
        )
        high = th.tensor(
            [self.tcp_workspace_x[1], self.tcp_workspace_y[1]], device=self.device
        )
        # outside of the workspace only the moves back inside are allowed
        a_min = th.clamp((low - tcp_xy) / max_step, max=0.0)
        a_max = th.clamp((high - tcp_xy) / max_step, min=0.0)
        return th.clamp(actions, min=a_min, max=a_max)

    def _tee_projection_to_goal_intersection(self) -> th.Tensor:
        """
        Fraction of the goal's footprint covered by the tee: warps the tee's mask
        pixels through its current pose into the goal's frame, rasterizes them,
        and intersects with the goal's mask.
        """
        obj_pose = self.object.get_pose()
        # tee's local frame -> world frame (current pose)
        tee_to_world = quat_to_zrot(obj_pose[:, 3:], device=self.device)
        tee_to_world[:, 0:2, 2] = obj_pose[:, 0:2]

        # tee-local -> world -> goal-local, in one transform
        tee_to_goal = th.matmul(self._world_to_goal_trans, tee_to_world)
        # warp every canonical mask grid point through it
        tees_in_goal = th.matmul(tee_to_goal, self._homo_uv.unsqueeze(0))
        tees_in_goal_xy = tees_in_goal[:, :2, :] / tees_in_goal[:, 2:3, :]

        tee_xy = tees_in_goal_xy[:, :, self._tee_mask_flat]  # [N, 2, K]

        # warped XY (goal frame) -> goal-mask pixel indices
        res = self.mask_resolution
        idx = th.floor((tee_xy + self.mask_half_width) * self._px_per_meter).long()
        valid = (
            (idx[:, 0, :] >= 0)
            & (idx[:, 0, :] < res)
            & (idx[:, 1, :] >= 0)
            & (idx[:, 1, :] < res)
        )

        n, _, k = idx.shape
        batch_idx = th.arange(n, device=self.device).view(-1, 1).expand(-1, k)

        # rasterize: mark which goal-grid pixels the warped tee footprint lands on
        final_render = th.zeros(n, res, res, dtype=th.bool, device=self.device)
        valid_flat = valid.reshape(-1)
        final_render[
            batch_idx.reshape(-1)[valid_flat],
            idx[:, 0, :].reshape(-1)[valid_flat],
            idx[:, 1, :].reshape(-1)[valid_flat],
        ] = True

        # overlap between warped tee footprint and the fixed goal footprint
        intersection = (final_render & self._tee_mask.unsqueeze(0)).sum(dim=(-1, -2))
        return intersection.float() / self._goal_area

    def _update_success(self) -> th.Tensor:
        """[N] the tee reached the goal, or with `success_hold_s` has stayed there that long without a break."""
        if self.success_hold_steps == 0:
            return self.tee_at_goal.clone()
        self.goal_held_steps = th.where(
            self.tee_at_goal,
            self.goal_held_steps + 1,
            th.zeros_like(self.goal_held_steps),
        )
        self.goal_reached |= self.tee_at_goal
        return self.goal_held_steps >= self.success_hold_steps

    def _is_episode_complete(self) -> th.Tensor:
        time_out_buf = self.episode_length_buf > self.max_episode_length
        self.tee_off_table_buf = self._is_tee_off_table()
        self.extras["tee_off_table"] = self.tee_off_table_buf.clone()

        self.reset_buf = time_out_buf | self.tee_off_table_buf
        if self.terminate_on_success:
            self.reset_buf |= self.success_buf

        # fill time out buffer for reward/value bootstrapping
        time_out_idx = (time_out_buf).nonzero(as_tuple=False).reshape((-1,))
        self.extras["time_outs"] = th.zeros_like(
            self.reset_buf, device=self.device, dtype=th.float32
        )
        self.extras["time_outs"][time_out_idx] = 1.0
        return self.reset_buf.nonzero(as_tuple=True)[0]

    def _is_tee_off_table(self) -> th.Tensor:
        """The tee origin left the table top or the tee fell below it."""
        tee_pos = self.object.get_pose()[:, :3]
        x, y, z = tee_pos.unbind(dim=-1)
        return (
            (x < self.table_x[0])
            | (x > self.table_x[1])
            | (y < self.table_y[0])
            | (y > self.table_y[1])
            | (z < self.table_top_z - self._TEE_FALL_Z)
        )

    def _build_agent_observations(self, obs: TensorDict) -> th.Tensor:
        """
        Planar observations; the TCP height and orientation are fixed, so they are omitted.
        The tee is described by its footprint centroid, the point the pose distance relies on.
        """
        tcp_xy = obs[Modality.TCP_POSE][:, :2]
        obj_pose = obs[Modality.OBJECT_POSE]
        tee_yaw = quat_to_z_euler(obj_pose[:, 3:])
        tee_centroid = obj_pose[:, :2] + self._rotate_xy(self._tee_centroid, tee_yaw)
        goal_yaw = self.goal_yaw
        goal_centroid = self.goal_pose[:, :2] + self._rotate_xy(
            self._tee_centroid, goal_yaw
        )
        yaw_err = tee_yaw - goal_yaw

        obs_components = [
            tcp_xy,  # absolute TCP position, w.r.t. the workspace limits
            tee_centroid - tcp_xy,  # TCP-to-tee position difference
            goal_centroid - tee_centroid,  # tee-to-goal position difference
            th.stack([th.sin(yaw_err), th.cos(yaw_err)], dim=-1),  # tee-to-goal yaw
            th.stack(
                [th.sin(tee_yaw), th.cos(tee_yaw)], dim=-1
            ),  # tee-yaw in world frame
        ]
        if self.observe_reference:
            obs_components.append(self._observe_reference_offset())
        if self.observe_force:
            obs_components.append(self._observe_contact_force())
        obs_tensor = th.cat(obs_components, dim=-1)
        self.extras["observations"]["critic"] = obs_tensor
        return obs_tensor

    def _tee_to_goal_pose_distance(self) -> th.Tensor:
        """
        Root mean square distance between the corresponding points of the tee footprint at its
        current pose and at the goal pose. Combines the position and rotation errors into meters:
            d^2 = |dc|^2 + 2 (1 - cos(dyaw)) r_g^2
        where dc is the displacement of the footprint centroids and r_g is the radius of gyration.
        """
        tee_pose = self.object.get_pose()
        yaw = quat_to_z_euler(tee_pose[:, 3:])
        tee_centroid = tee_pose[:, :2] + self._rotate_xy(self._tee_centroid, yaw)
        goal_yaw = self.goal_yaw
        goal_centroid = self.goal_pose[:, :2] + self._rotate_xy(
            self._tee_centroid, goal_yaw
        )

        centroid_err_sq = (tee_centroid - goal_centroid).square().sum(dim=-1)
        rot_err_sq = 2 * (1 - th.cos(yaw - goal_yaw)) * self._tee_gyration_sq
        return th.sqrt(centroid_err_sq + rot_err_sq)

    def _tee_footprint_extent(self, yaw: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """[N, 2] min and max xy offsets of the tee footprint from its origin at the [N] `yaw`."""
        corners = th.tensor(
            [
                (cx + sx * hx, cy + sy * hy)
                for (cx, cy), (hx, hy) in self._TEE_FOOTPRINT_BOXES
                for sx in (-1, 1)
                for sy in (-1, 1)
            ],
            device=self.device,
        )
        rotated = self._rotate_xy(corners.unsqueeze(0), yaw.unsqueeze(-1))
        return rotated.amin(dim=1), rotated.amax(dim=1)

    @staticmethod
    def _rotate_xy(xy: th.Tensor, yaw: th.Tensor) -> th.Tensor:
        """Rotates the [2] or [N, 2] `xy` vectors by the [N] `yaw` angles."""
        cos, sin = th.cos(yaw), th.sin(yaw)
        x, y = xy[..., 0], xy[..., 1]
        return th.stack([cos * x - sin * y, sin * x + cos * y], dim=-1)

    def _reward_pose_progress(self) -> th.Tensor:
        # Undiscounted potential difference (phi = -d / scale): sums up to the episode's total progress.
        # The discounted form would pay (1 - gamma) * d / scale per step, i.e. more when further away.
        # Divided by dt, as the reward scales are multiplied by it.
        progress = (self.last_pose_dist - self.pose_dist) / self.pose_dist_scale
        return progress / self.policy_dt

    def _reward_pose_alignment(self) -> th.Tensor:
        return 1 - th.tanh(self.pose_dist / self.pose_dist_scale)

    def _reward_tcp_approach(self) -> th.Tensor:
        # progress-style like the pose progress, so staying next to the tee isn't rewarded
        progress = (self.last_tcp_dist - self.tcp_dist) / self.pose_dist_scale
        return progress / self.policy_dt

    def _sample_tcp_start_poses(self, tee_pose: th.Tensor, seeded: bool) -> th.Tensor:
        """[N, 7] episode start poses of the TCP for the [N, 7] `tee_pose`s (see `tcp_start_randomization`)."""
        num = tee_pose.shape[0]
        poses = th.tensor(
            [*self.tcp_start_xy, self.tcp_height, *self.tcp_quat],
            device=self.device,
            dtype=th.float32,
        ).repeat(num, 1)
        if seeded or self.tcp_start_rand_prob <= 0.0:
            return poses
        u = th.rand(num, 3, device=self.device)
        (x0, x1), (y0, y1) = self.tcp_start_rand_x, self.tcp_start_rand_y
        xy = th.stack([x0 + u[:, 1] * (x1 - x0), y0 + u[:, 2] * (y1 - y0)], dim=-1)
        dist = self._xy_to_tee_footprint_distance(xy, tee_pose)
        moved = (u[:, 0] < self.tcp_start_rand_prob) & (
            dist >= self.tcp_start_rand_min_tee_dist
        )
        poses[moved, :2] = xy[moved]
        return poses

    def _tcp_to_tee_footprint_distance(self) -> th.Tensor:
        """
        Planar distance from the TCP to the closest point of the tee footprint, i.e. the
        spot the TCP can actually reach, instead of the tee origin lying inside the crossbar.
        """
        return self._xy_to_tee_footprint_distance(
            self.manipulator.get_tcp_pose()[:, :2], self.object.get_pose()
        )

    def _xy_to_tee_footprint_distance(
        self, xy: th.Tensor, tee_pose: th.Tensor
    ) -> th.Tensor:
        """Planar distance from the [N, 2] `xy` points to the footprints of the [N, 7] `tee_pose`s."""
        tcp_xy = xy
        yaw = quat_to_z_euler(tee_pose[:, 3:])
        # TCP expressed in the tee frame
        local = self._rotate_xy(tcp_xy - tee_pose[:, :2], -yaw)
        # distance to the union of boxes (zero inside)
        dists = []
        for center, half_size in self._TEE_FOOTPRINT_BOXES:
            c = th.tensor(center, device=self.device)
            h = th.tensor(half_size, device=self.device)
            q = (local - c).abs() - h
            dists.append(th.linalg.vector_norm(th.clamp(q, min=0.0), dim=-1))
        return th.stack(dists, dim=-1).min(dim=-1).values

    def _action_l2_weight(self) -> th.Tensor:
        """[N] the `action_l2` weight at the TCP distance to the tee footprint (1 near the tee, 0 far from it)."""
        if self.action_l2_far_m is None:
            return th.ones_like(self.tcp_dist)
        span = self.action_l2_far_m - self.action_l2_near_m
        return ((self.action_l2_far_m - self.tcp_dist) / span).clamp(0.0, 1.0)

    def _reward_action_l2(self) -> th.Tensor:
        return self._action_l2_weight() * (self.actions**2).sum(dim=-1)

    def _reward_goal_hold(self) -> th.Tensor:
        if self.success_hold_steps == 0:
            return th.zeros_like(self.pose_dist)
        change = self.goal_held_steps - self.last_goal_held_steps
        return change / self.success_hold_steps / self.policy_dt

    def _reward_goal_action_l2(self) -> th.Tensor:
        return self.tee_at_goal * (self.actions**2).sum(dim=-1)

    def _reward_action_rate(self) -> th.Tensor:
        change = ((self.actions - self.last_actions) ** 2).sum(dim=-1)
        # no previous action at an episode's first step
        return th.where(self.episode_length_buf > 1, change, th.zeros_like(change))

    def _update_tee_contact(self) -> None:
        raw = self.manipulator.get_contacts_with(self.object).bool()
        if self.tee_contact_gap_steps > 0:
            self.tee_contact_since_raw = th.where(
                raw,
                th.zeros_like(self.tee_contact_since_raw),
                self.tee_contact_since_raw + 1.0,
            )
            bridged = (
                self.last_tee_contact
                & (self.tee_contact_since_raw <= self.tee_contact_gap_steps)
                & (self.tcp_dist <= self.tee_contact_gap_m)
            )
            self.tee_contact = raw | bridged
        else:
            self.tee_contact = raw
        first = self.episode_length_buf <= 1
        changed = (self.tee_contact != self.last_tee_contact) & ~first
        short = (1.0 - self.tee_contact_segment / self.tee_contact_dwell_steps).clamp(
            min=0.0
        )
        self.tee_contact_dwell_penalty = th.where(changed, short, th.zeros_like(short))
        self.tee_contact_segment = th.where(
            changed | first,
            th.ones_like(self.tee_contact_segment),
            self.tee_contact_segment + 1.0,
        )
        broken = (
            self.last_tee_contact & ~self.tee_contact & (self.episode_length_buf > 1)
        )
        self.tee_contact_steps += self.tee_contact.float()
        self.tee_contact_run = th.where(
            self.tee_contact,
            self.tee_contact_run + 1.0,
            th.zeros_like(self.tee_contact_run),
        )
        self.tee_contact_breaks += broken.float()

    def _reward_tee_contact(self) -> th.Tensor:
        paid = self.tee_contact & ~self.tee_at_goal
        if self.tee_contact_productive:
            paid = paid & (self.pose_dist < self.last_pose_dist)
        return paid.float()

    def _reward_tee_contact_streak(self) -> th.Tensor:
        ramp = (self.tee_contact_run / self.tee_contact_streak_steps).clamp(max=1.0)
        paid = (
            self.tee_contact
            & ~self.tee_at_goal
            & (self.pose_dist < self.last_pose_dist)
        )
        return ramp * paid.float()

    def _reward_tee_contact_dwell(self) -> th.Tensor:
        return self.tee_contact_dwell_penalty

    def _reward_tee_contact_break(self) -> th.Tensor:
        broken = self.last_tee_contact & ~self.tee_contact
        return (broken & (self.episode_length_buf > 1)).float()

    def _reward_success_bonus(self) -> th.Tensor:
        # divided by dt, so the scale is the bonus value of a single successful step
        return self.success_buf.float() / self.policy_dt
