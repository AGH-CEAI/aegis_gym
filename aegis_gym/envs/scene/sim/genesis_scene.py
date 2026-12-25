import math
from typing import Any

import genesis as gs
import numpy as np
import torch as th
from genesis.vis.camera import Camera

from aegis_gym.aux.logging import get_logger
from aegis_gym.config.types import (
    CAMERAS_LINKS,
    POLICY_PREVIEW_SEEDS,
    Algorithm,
    CameraModality,
    CameraName,
    CamerasSetup,
    Control,
    EnvCfg,
    ExpConfig,
    RobotCfg,
)
from aegis_gym.envs.manipulator import BaseManipulator, GenesisManipulator
from aegis_gym.envs.objects import (
    BaseObject,
    GenesisObjectsFactory,
    ObjectProperties,
    ObjectType,
)
from aegis_gym.envs.utils.camera_pose import scene_camera_offset

from ..base_scene import BaseScene, RandomizationType


class GenesisScene(BaseScene):
    # The observation cameras' near clipping plane [m]. Genesis' default started to clip 0.1 m
    CAMERA_NEAR = 0.001

    def __init__(
        self,
        cfg: ExpConfig,
        device: th.device,
    ):
        logger = get_logger("GenesisScene")
        cfg_env = cfg.env_cfg
        cfg_dr = cfg.dr_cfg
        super().__init__(device=device, enable_plotjuggler=cfg.args.enable_plotjuggler)
        self.CONTROL_TYPE = Control.SIM
        self._randomization_fns = {
            RandomizationType.CAMERAS_EXTRINSICS: self._rand_cameras_extrinsics,
            RandomizationType.MANIPULATOR_MAX_SPEED: self._rand_manipulator_max_speed,
            RandomizationType.MANIPULATOR_PD_GAINS: self._rand_manipulator_pd_gains,
            RandomizationType.ADMITTANCE_DYNAMICS: self._rand_admittance_dynamics,
            RandomizationType.FT_SENSOR_BIAS: self._rand_ft_sensor_bias,
            RandomizationType.FT_SENSOR_DRIFT: self._rand_ft_sensor_drift,
            RandomizationType.FT_SENSOR_DYNAMICS: self._rand_ft_sensor_dynamics,
            RandomizationType.OBJECT_PHYSICS: self._rand_object_physics,
            RandomizationType.OBJECT_COLOR: self._rand_object_color,
        }
        self._cfg_env = cfg_env
        self._cfg_dr = cfg_dr
        self._cfg_robot = cfg.robot_cfg
        self._extract_config()

        match cfg.args.algorithm:
            case Algorithm.RL:
                self.use_cameras = cfg.rl_cfg.use_cameras
            case Algorithm.BC:
                self.use_cameras = cfg.bc_cfg.use_cameras
        self._setup_preview_config(cfg=cfg)

        logger.info(
            f"f_c: {1 / self.ctrl_dt} Hz | f_pi: {1 / self.policy_dt} Hz | Action: {self.sim_substeps} steps | Max speed: {self._max_linear_speed} m/s ; {self._max_angular_speed} rad/s"
        )

        self._cameras: dict[CameraName, Camera] = {}
        self._mask_labels: th.Tensor | None = None  # see `enable_object_masks()`
        self._object_masks: dict[CameraName, th.Tensor] = {}
        # the cameras to render anew without a simulation step, see `invalidate_images()`
        self._stale_cameras: set[CameraName] = set()
        self._object_colors: th.Tensor | None = (
            None  # [N, 3], see `enable_object_masks()`
        )
        self._object_nominal_color: th.Tensor | None = None
        self._object_render_gray = 1.0
        self._cameras_modalities: dict[CameraName, tuple[CameraModality]] = {}
        self._dr_cam_base_offsets: dict[CameraName, np.ndarray] = {}
        self._dr_cam_extrinsics_active: bool = self._cfg_dr.cameras_extrinsics.enabled
        self._setup_scene(cfg=cfg)

        self._global_entity_cnt = 0
        self._entity_registry: dict[int, BaseObject] = {}

    def _extract_config(self) -> None:
        self.num_envs = self._cfg_env.num_envs
        # TODO(issue##117) redesign the whole camera preview system
        self.show_cameras_gui = self._cfg_env.visualize_camera

        self.num_obs = self._cfg_env.num_obs
        self.num_privileged_obs = None
        self.num_actions = self._cfg_env.num_actions
        self.image_width = self._cfg_env.image_resolution[0]
        self.image_height = self._cfg_env.image_resolution[1]
        self.rgb_image_shape = (3, self.image_height, self.image_width)
        self.show_cell = self._cfg_env.visualize_cell
        self.cameras_setup = self._cfg_env.cameras_setup
        self.table_size = self._cfg_env.table_size
        self.workbench_size = self._cfg_env.workbench_size
        self.table_friction = self._cfg_env.table_friction

        self.ctrl_dt = self._cfg_env.ctrl_dt
        self.policy_dt = self._cfg_env.policy_dt

        substeps = self.policy_dt / self.ctrl_dt
        assert substeps.is_integer(), (
            f"The policy time step ({self.policy_dt} s) must be an integer "
            f"multiple of the control time step ({self.ctrl_dt} s), got {substeps}."
        )
        self.sim_substeps = int(substeps)
        self.admittance_substeps = int(self._cfg_robot.admittance_substeps)
        if (
            self.admittance_substeps < 1
            or self.sim_substeps % self.admittance_substeps != 0
        ):
            raise ValueError(
                f"admittance_substeps ({self.admittance_substeps}) must be a positive divisor "
                f"of sim_substeps ({self.sim_substeps})."
            )
        self.max_episode_length = math.ceil(
            self._cfg_env.episode_length_s / self.policy_dt
        )

        self._max_linear_speed = self._cfg_env.action_max_linear_speed
        self._max_angular_speed = self._cfg_env.action_max_angular_speed

    def _setup_preview_config(self, cfg: ExpConfig) -> None:
        self._preview_cam: Camera | None = None
        self._preview_resolution = tuple(cfg.logger_cfg.policy_preview_resolution)
        # With the visual observations, the preview records the observation cameras instead, as the
        # batch renderer would render an extra preview camera at every policy step, for all envs
        self._preview_enabled = (
            cfg.logger_cfg.enable_policy_preview and not self.use_cameras
        )
        num_preview_envs = min(self.num_envs, len(POLICY_PREVIEW_SEEDS))
        self._preview_envs_idx = list(range(num_preview_envs))

    def _setup_scene(self, cfg: ExpConfig) -> None:
        self.gs_scene = self._setup_create_scene(cfg.env_cfg, cfg.args.disable_headless)
        self._setup_create_plane(self.gs_scene)
        self._setup_create_table(self.gs_scene, True)
        if self.use_cameras:
            self._setup_create_cameras(
                self.gs_scene,
                self.cameras_setup,
                cfg.args.debug_preview_vis_obs,
            )
            self._setup_create_lighting(self.gs_scene)

    def _setup_create_scene(self, env_cfg: EnvCfg, show_viewer: bool) -> gs.Scene:
        renderer = (
            gs.options.renderers.BatchRenderer(use_rasterizer=env_cfg.use_rasterizer)
            if self.use_cameras
            else gs.options.renderers.Rasterizer()
        )
        return gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.policy_dt / self.admittance_substeps,
                substeps=self.sim_substeps // self.admittance_substeps,
            ),
            rigid_options=gs.options.RigidOptions(
                dt=self.ctrl_dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
                batch_dofs_info=True,  # Enables (n_evs, n_dofs) shape
                batch_links_info=True,  # Enables (n_envs, n_links, ...) shapes
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=(
                    self._preview_envs_idx
                    if self._preview_enabled
                    else list(range(self.num_envs))
                ),
                split_envs=self._preview_enabled,
                shadow=True,
                plane_reflection=False,
            ),
            viewer_options=gs.options.ViewerOptions(
                # refresh_rate=int(0.5 / self.ctrl_dt),
                refresh_rate=60,
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
            renderer=renderer,
            show_viewer=show_viewer,
        )

    def _setup_create_plane(self, scene: gs.Scene) -> None:
        plane_z = -self.workbench_size[2] if self.show_cell else 0.0
        scene.add_entity(
            gs.morphs.Plane(pos=(0, 0, plane_z)),
            surface=gs.surfaces.Default(color=(0.98, 0.98, 0.98)),
        )

    def _setup_create_table(self, scene: gs.Scene, show_cell: bool) -> None:
        if not show_cell:
            return

        self.table = scene.add_entity(
            gs.morphs.Box(
                size=self.table_size,
                pos=(
                    self.table_size[0] / 2 + self.workbench_size[0] / 2,
                    0.0,
                    self.table_size[2] / 2 - self.workbench_size[2],
                ),
                fixed=True,
            ),
            surface=gs.surfaces.Default(color=(1.0, 0.96, 0.92)),
            material=gs.materials.Rigid(
                friction=self.table_friction, coup_friction=self.table_friction
            ),
        )

    def _setup_create_cameras(
        self, scene: gs.Scene, cameras_setup: CamerasSetup, show_cameras_gui: bool
    ) -> None:

        def_pos = (0.0, 0.0, 0.0)
        match cameras_setup:
            case CamerasSetup.DEFAULT:
                scene_cam = self._cfg_env.scene_camera
                self._setup_add_camera(
                    scene=scene,
                    name=CameraName.CAMERA_SCENE,
                    pos=def_pos,
                    fov=38 if scene_cam is None else scene_cam.fov,
                )
                self._setup_add_camera(
                    scene=scene, name=CameraName.CAMERA_TOOL_LEFT, pos=def_pos, fov=30
                )
                self._setup_add_camera(
                    scene=scene, name=CameraName.CAMERA_TOOL_RIGHT, pos=def_pos, fov=30
                )
            case CamerasSetup.SCENE_DUAL:
                self._setup_add_camera(
                    scene=scene,
                    name=CameraName.CAMERA_SCENE_LEFT,
                    pos=(1.25, 0.3, 0.3),
                    fov=60,
                )
                self._setup_add_camera(
                    scene=scene,
                    name=CameraName.CAMERA_SCENE_RIGHT,
                    pos=(1.25, -0.3, 0.3),
                    fov=60,
                )

        if show_cameras_gui:
            self._record_cam = scene.add_camera(
                res=(1280, 720),
                pos=(1.5, 0.0, 0.2),
                lookat=(0.0, 0.0, 0.2),
                fov=60,
                GUI=self.show_cameras_gui,
                debug=True,
            )

    def _setup_create_lighting(self, scene: gs.Scene) -> None:
        scene.add_light(
            pos=(0.0, 0.0, 2.46),
            dir=(1.0, 1.0, -1.0),
            color=(1.0, 1.0, 1.0),
            intensity=0.6,
            directional=False,
            castshadow=True,
            cutoff=90.0,
        )

    def _setup_add_camera(
        self,
        scene: gs.Scene,
        name: CameraName,
        pos: tuple[float, float, float],
        fov: float,  # deg
        lookat: tuple[float, float, float] = (0.0, 0.0, 0.0),
        resolution: tuple | None = None,
        show_cameras_gui: bool = False,
    ):
        if resolution is None:
            resolution = (self.image_width, self.image_height)
        self._cameras[name] = scene.add_camera(
            res=resolution,
            pos=pos,
            lookat=lookat,
            fov=fov,
            near=self.CAMERA_NEAR,
            GUI=show_cameras_gui,
        )
        self._cameras_modalities[name] = (CameraModality.RGB,)

    def _setup_attach_cameras(self):
        if self.cameras_setup != CamerasSetup.DEFAULT:
            return

        scene_offset_T = np.array(
            [
                [0.0, 0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        if self._cfg_env.scene_camera is None:
            get_logger("GenesisScene").warning(
                "env.scene_camera is not set: the scene camera is at its nominal URDF pose, "
                "which doesn't match the real one"
            )
        else:
            link = self.manipulator.get_robot_link(
                link=CAMERAS_LINKS[CameraName.CAMERA_SCENE]
            )
            scene_offset_T = scene_camera_offset(
                self._cfg_env.scene_camera,
                link_pos=link.get_pos().reshape(-1, 3)[0].cpu().numpy(),
                link_quat=link.get_quat().reshape(-1, 4)[0].cpu().numpy(),
            )
        tool_offset_T = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -0.03],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        self._attach_cameras(
            offsets={
                CameraName.CAMERA_SCENE: scene_offset_T,
                CameraName.CAMERA_TOOL_LEFT: tool_offset_T,
                CameraName.CAMERA_TOOL_RIGHT: tool_offset_T,
            }
        )
        self._cache_camera_base_offsets(
            offset_scene=scene_offset_T, offset_tool=tool_offset_T
        )

    def _attach_cameras(self, offsets: dict[CameraName, np.ndarray]) -> None:
        """Attaches the cameras to their robot links, at the given link -> camera offsets."""
        for cam_name, offset in offsets.items():
            link = self.manipulator.get_robot_link(link=CAMERAS_LINKS[cam_name])
            self._cameras[cam_name].attach(link, offset)
            self._cameras[cam_name].move_to_attach()

    def _cache_camera_base_offsets(
        self, offset_scene: np.ndarray, offset_tool: np.ndarray
    ) -> None:
        if not self._cfg_dr.enabled:
            return
        if self.cameras_setup != CamerasSetup.DEFAULT:
            raise NotImplementedError(
                f"The cameras setup `{self.cameras_setup}` is not supported."
            )

        self._dr_cam_base_offsets = {
            CameraName.CAMERA_SCENE: offset_scene.copy(),
            CameraName.CAMERA_TOOL_LEFT: offset_tool.copy(),
            CameraName.CAMERA_TOOL_RIGHT: offset_tool.copy(),
        }

    def get_policy_dt(self) -> float:
        return self.policy_dt

    def set_nominal_domain(self) -> None:
        self.manipulator.max_linear_speed = self._max_linear_speed
        self.manipulator.max_angular_speed = self._max_angular_speed
        self.manipulator.set_joints_pd_gains()
        self._attach_cameras(offsets=self._dr_cam_base_offsets)
        no_offset = th.zeros(self.num_envs, 6, device=self.device)
        self.manipulator.set_ft_residual_bias(no_offset)
        self.manipulator.set_ft_drift(rate=no_offset, walk_std=no_offset[0])
        self.manipulator.reset_nominal_ft_dynamics()
        self.manipulator.reset_nominal_admittance()
        for obj in self._entity_registry.values():
            if hasattr(obj, "reset_nominal_physics"):
                obj.reset_nominal_physics()
        if self._object_colors is not None:
            self._object_colors[:] = self._object_nominal_color

    def add_preview_camera(
        self, pos: tuple[float, float, float], lookat: tuple[float, float, float]
    ) -> None:
        if not self._preview_enabled:
            return
        self._preview_cam = self.gs_scene.add_camera(
            res=self._preview_resolution, pos=pos, lookat=lookat, fov=45, GUI=False
        )

    def is_preview_available(self) -> bool:
        return self._preview_cam is not None

    def has_observation_cameras(self) -> bool:
        return bool(self._cameras)

    def render_preview(self) -> th.Tensor:
        if self._preview_cam is None:
            raise RuntimeError(
                "The preview camera is missing: enable it with `--record` (or `enable_policy_preview`"
                " in the logger config), and add it "
                "with `add_preview_camera()` before building the scene."
            )
        rgb, _, _, _ = self._preview_cam.render(
            rgb=True, depth=False, segmentation=False, normal=False
        )
        rgb = th.as_tensor(rgb)
        if rgb.dim() == 3:  # single rendered env
            rgb = rgb.unsqueeze(0)
        return rgb[..., :3].to(dtype=th.uint8)

    def enable_object_masks(
        self,
        entity_idx: int,
        nominal_color: tuple[float, float, float] | None = None,
        render_color: tuple[float, float, float] | None = None,
    ) -> None:
        """
        From now on the cameras render the segmentation with the RGB (in the same render call) and
        `get_object_mask()` gives the pixels of the entity `entity_idx` (Genesis' `entity.idx`).
        With `nominal_color`, its pixels are recoloured to it (the per-env `OBJECT_COLOR`
        randomization draws others), keeping the shading of its `render_color` (neutral grey).
        """
        if nominal_color is not None:
            if render_color is None:
                raise ValueError(
                    "enable_object_masks() with nominal_color requires render_color."
                )
            render_gray = float(np.mean(render_color))
            if render_gray <= 0.0:
                raise ValueError(
                    f"render_color mean must be > 0 for recolouring, got {render_color}."
                )
            if render_gray < 0.1 and hasattr(self, "logger"):
                self.logger.warning(
                    f"render_color={render_color} is very dark (mean={render_gray:.3f}); "
                    "recolouring amplifies 8-bit shading quantization. Use neutral grey (e.g. 0.5)."
                )
            self._object_nominal_color = th.tensor(nominal_color, device=self.device)
            self._object_colors = self._object_nominal_color.repeat(self.num_envs, 1)
            self._object_render_gray = render_gray
        if not self._cameras:
            if hasattr(self, "logger"):
                self.logger.warning(
                    "enable_object_masks() called with no cameras configured; skipping masks."
                )
            return
        camera = next(iter(self._cameras.values()))
        # no public API maps the segmentation labels to the entities
        idxc_map = camera._batch_renderer._geom_retriever.seg_color_map.idxc_map
        labels = [
            label
            for label, key in idxc_map.items()
            if (key[0] if isinstance(key, tuple) else key) == entity_idx
        ]
        if not labels:
            raise ValueError(f"The entity {entity_idx} has no segmentation labels.")
        self._mask_labels = th.tensor(labels, device=self.device)

    def get_camera_view(
        self, camera: CameraName
    ) -> tuple[th.Tensor, float, tuple[int, int]]:
        """[B, 4, 4] camera -> world (OpenGL convention), the vertical fov [deg], (width, height)."""
        cam = self._cameras[camera]
        transform = th.as_tensor(cam.get_transform(), device=self.device).float()
        if transform.dim() == 2:
            transform = transform.unsqueeze(0).expand(self.num_envs, 4, 4)
        return transform, float(cam.fov), tuple(cam.res)

    def get_object_mask(self, camera: CameraName) -> th.Tensor | None:
        """[B, H, W] bool, the pixels of the `enable_object_masks()` entity in the last image of `camera`."""
        return self._object_masks.get(camera)

    def invalidate_images(self) -> None:
        # Genesis renders once per simulation step: after a reset without a step it would return the
        # image from before the reset
        self._stale_cameras = set(self._cameras)

    def observe_camera(self, camera: CameraName, modality: CameraModality) -> th.Tensor:
        if not modality == CameraModality.RGB:
            raise ValueError(
                "The current implementation of Genesis Simulator doesn't support different cameras modalities!"
            )
        with_masks = self._mask_labels is not None
        rgb, _, seg, _ = self._cameras[camera].render(
            rgb=True,
            depth=False,
            segmentation=with_masks,
            normal=False,
            force_render=camera in self._stale_cameras,
        )
        self._stale_cameras.discard(camera)
        if with_masks:
            seg = th.as_tensor(seg, device=self.device).long()
            seg = seg[..., 0] if seg.dim() == 4 else seg
            self._object_masks[camera] = th.isin(seg, self._mask_labels)
        rgb = rgb.permute(0, 3, 1, 2)[:, :3]  # (B, 3, H, W)
        rgb = th.clamp(rgb, 0.0, 255.0).div_(255.0)
        if self._object_colors is not None:
            shading = rgb.mean(dim=1, keepdim=True) / self._object_render_gray
            recoloured = (self._object_colors[:, :, None, None] * shading).clamp(
                0.0, 1.0
            )
            rgb = th.where(self._object_masks[camera].unsqueeze(1), recoloured, rgb)
        return rgb

    def _shutdown(self) -> None:
        if hasattr(self, "manipulator") and self.manipulator is not None:
            del self.manipulator

    def add_entity(self, entity: ObjectType, properties: ObjectProperties) -> Any:
        f = GenesisObjectsFactory(device=self.device, gs_scene=self.gs_scene)
        obj = f.create_object(
            obj_type=entity,
            obj_properties=properties,
        )
        self._entity_registry[self._global_entity_cnt] = obj
        self._global_entity_cnt += 1
        return obj

    def add_manipulator(self, cfg: RobotCfg) -> None:
        self.manipulator = GenesisManipulator(
            num_envs=self.num_envs,
            gs_scene=self.gs_scene,
            cameras_obs_getter=self.observe_camera,
            available_cameras=self._cameras_modalities,
            cfg_robot=cfg,
            cfg_dr=self._cfg_dr,
            show_cell=self.show_cell,
            policy_dt=self.policy_dt,
            max_linear_speed=self._max_linear_speed,
            max_angular_speed=self._max_angular_speed,
            device=self.device,
            admittance_substeps=self.admittance_substeps,
            obs_lead_s=self._cfg_env.obs_lead_s,
        )

    def _build(self) -> None:
        for obj in self._entity_registry.values():
            obj.create()

        self.gs_scene.build(
            n_envs=self.num_envs
            # env_spacing=(1.0, 1.0),
        )
        if self.use_cameras:
            self._setup_attach_cameras()
        self.manipulator.set_joints_pd_gains()

    def _get_manipulator(self) -> BaseManipulator:
        return self.manipulator

    def _update_state(self) -> None:
        pass

    def pre_step(self) -> None:
        pass

    def step(self) -> None:
        if self.manipulator.has_pending_admittance_step():
            self.manipulator.execute_admittance_substeps(self.gs_scene.step)
        else:
            for _ in range(self.admittance_substeps):
                self.gs_scene.step()
        self.update_state()

    def _rand_cameras_extrinsics(self, _envs_idx: th.Tensor) -> None:
        cam_cfg = self._cfg_dr.cameras_extrinsics
        if not (
            cam_cfg.enabled
            and self._dr_cam_extrinsics_active
            and self._dr_cam_base_offsets
        ):
            return

        perturbed_offsets: dict[CameraName, np.ndarray] = {}
        for cam_name, base_offset in self._dr_cam_base_offsets.items():
            if cam_name == CameraName.CAMERA_SCENE:
                per_cam = cam_cfg.scene_cam
            elif cam_name in (
                CameraName.CAMERA_TOOL_LEFT,
                CameraName.CAMERA_TOOL_RIGHT,
            ):
                per_cam = cam_cfg.tool_cams
            else:
                raise ValueError(f"Wrong camera: {cam_name}")

            perturb = self._make_random_se3_perturbation(
                per_cam.translation_std, per_cam.rotation_std_deg
            )
            perturbed_offsets[cam_name] = (base_offset @ perturb).astype(np.float32)
        self._attach_cameras(offsets=perturbed_offsets)

    def _make_random_se3_perturbation(
        self,
        translation_std: float,
        rotation_std_deg: float,
    ) -> np.ndarray:
        t = np.random.randn(3) * translation_std
        angles = np.random.randn(3) * math.radians(rotation_std_deg)
        rx, ry, rz = angles
        Rx = np.array(
            [
                [1, 0, 0],
                [0, math.cos(rx), -math.sin(rx)],
                [0, math.sin(rx), math.cos(rx)],
            ]
        )
        Ry = np.array(
            [
                [math.cos(ry), 0, math.sin(ry)],
                [0, 1, 0],
                [-math.sin(ry), 0, math.cos(ry)],
            ]
        )
        Rz = np.array(
            [
                [math.cos(rz), -math.sin(rz), 0],
                [math.sin(rz), math.cos(rz), 0],
                [0, 0, 1],
            ]
        )
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = Rz @ Ry @ Rx
        T[:3, 3] = t
        return T

    def _rand_manipulator_max_speed(self, envs_idx: th.Tensor) -> None:
        cfg = self._cfg_dr.max_speed
        if not cfg.enabled:
            return

        lin_speed_noise = cfg.linear_speed_noise
        ang_speed_noise = cfg.angular_speed_noise

        lin_scale = (
            1.0 + (th.rand(1, device=self.device).item() * 2.0 - 1.0) * lin_speed_noise
        )
        ang_scale = (
            1.0 + (th.rand(1, device=self.device).item() * 2.0 - 1.0) * ang_speed_noise
        )

        self.manipulator.max_linear_speed = self._max_linear_speed * lin_scale
        self.manipulator.max_angular_speed = self._max_angular_speed * ang_scale

    def _rand_manipulator_pd_gains(self, envs_idx: th.Tensor) -> None:
        cfg = self._cfg_dr.pd_gains
        if not cfg.enabled:
            return

        n_dofs = self.manipulator.get_n_dofs()
        kp_scale = (
            1.0
            + (th.rand(self.num_envs, n_dofs, device=self.device) * 2.0 - 1.0)
            * cfg.kp_noise
        )
        kv_scale = (
            1.0
            + (th.rand(self.num_envs, n_dofs, device=self.device) * 2.0 - 1.0)
            * cfg.kv_noise
        )

        self.manipulator.set_joints_pd_gains(kp_gain=kp_scale, kv_gain=kv_scale)

    def _rand_admittance_dynamics(self, envs_idx: th.Tensor) -> None:
        cfg = self._cfg_dr.admittance
        if not cfg.enabled:
            return

        n = len(envs_idx)
        u = th.rand(n, 4, device=self.device)

        def sample(col: int, low_high: list[float]) -> th.Tensor:
            low, high = low_high
            return low + u[:, col] * (high - low)

        mass = self._cfg_robot.admittance_mass * sample(0, cfg.mass_scale_range)
        stiffness = self._cfg_robot.admittance_stiffness * sample(
            1, cfg.stiffness_scale_range
        )
        damping_ratio = self._cfg_robot.admittance_damping_ratio * sample(
            2, cfg.damping_ratio_scale_range
        )
        tracking_lag = sample(3, cfg.tracking_lag_s_range)
        self.manipulator.set_admittance_dynamics(
            mass=mass,
            stiffness=stiffness,
            damping_ratio=damping_ratio,
            tracking_lag_s=tracking_lag,
            envs_idx=envs_idx,
        )

    def _rand_object_color(self, envs_idx: th.Tensor) -> None:
        cfg = self._cfg_dr.object_color
        if not cfg.enabled or self._object_colors is None:
            return
        n = len(envs_idx)
        colors = th.rand(n, 3, device=self.device)
        if cfg.palette:
            palette = th.tensor(cfg.palette, device=self.device, dtype=th.float32)
            from_palette = th.rand(n, device=self.device) < cfg.palette_prob
            picked = palette[th.randint(len(palette), (n,), device=self.device)]
            colors = th.where(from_palette.unsqueeze(1), picked, colors)
        self._object_colors[envs_idx] = colors

    def _rand_ft_sensor_bias(self, envs_idx: th.Tensor) -> None:
        cfg = self._cfg_dr.ft_sensor_bias
        if not cfg.enabled:
            return

        ranges = th.tensor([[*cfg.force_range, *cfg.torque_range]], device=self.device)
        bias = (th.rand(len(envs_idx), 6, device=self.device) * 2.0 - 1.0) * ranges
        self.manipulator.set_ft_residual_bias(bias, envs_idx=envs_idx)

    def _rand_ft_sensor_drift(self, envs_idx: th.Tensor) -> None:
        cfg = self._cfg_dr.ft_sensor_drift
        if not cfg.enabled:
            return

        ranges = th.tensor(
            [[*cfg.force_rate_range, *cfg.torque_rate_range]], device=self.device
        )
        rate = (th.rand(len(envs_idx), 6, device=self.device) * 2.0 - 1.0) * ranges
        walk = th.tensor(
            [*cfg.force_walk_std, *cfg.torque_walk_std], device=self.device
        )
        self.manipulator.set_ft_drift(rate, walk, envs_idx=envs_idx)

    def _rand_ft_sensor_dynamics(self, envs_idx: th.Tensor) -> None:
        cfg = self._cfg_dr.ft_sensor_dynamics
        if not cfg.enabled:
            return

        n = len(envs_idx)
        b_lo, b_hi = cfg.viscous_damping_range
        k_lo, k_hi = cfg.cable_stiffness_range
        viscous = b_lo + th.rand(n, 2, device=self.device) * (b_hi - b_lo)
        # Cable pull can point in either direction along each axis
        cable_mag = k_lo + th.rand(n, 2, device=self.device) * (k_hi - k_lo)
        cable_sign = th.where(th.rand(n, 2, device=self.device) < 0.5, -1.0, 1.0)
        noise_std = th.tensor(
            cfg.motion_noise_std, dtype=th.float32, device=self.device
        )
        self.manipulator.set_ft_dynamics(
            viscous_damping=viscous,
            cable_stiffness=cable_mag * cable_sign,
            motion_noise_std=noise_std,
            motion_noise_corr=cfg.motion_noise_corr,
            envs_idx=envs_idx,
        )

    def _rand_object_physics(self, envs_idx: th.Tensor) -> None:
        cfg = self._cfg_dr.object_physics
        if not cfg.enabled:
            return

        n = len(envs_idx)
        f_lo, f_hi = cfg.friction_ratio_range
        m_lo, m_hi = cfg.mass_scale_range
        for obj in self._entity_registry.values():
            if obj.properties.fixed or not obj.properties.collision:
                continue
            if not hasattr(obj, "set_friction_ratio"):
                continue
            friction_ratio = f_lo + th.rand(n, device=self.device) * (f_hi - f_lo)
            mass_scale = m_lo + th.rand(n, device=self.device) * (m_hi - m_lo)
            obj.set_friction_ratio(friction_ratio, envs_idx=envs_idx)
            obj.set_mass_scale(mass_scale, envs_idx=envs_idx)
