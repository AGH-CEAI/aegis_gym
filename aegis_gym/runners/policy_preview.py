import math
from pathlib import Path
from typing import ClassVar, Protocol, runtime_checkable

import cv2
import numpy as np
import torch as th
from clearml import Task
from tensordict import TensorDict
from tqdm import tqdm

from aegis_gym.aux.logging import get_logger
from aegis_gym.aux.utils import list_clearml_checkpoint_artifacts
from aegis_gym.config import LaunchArgs
from aegis_gym.config.types import (
    IMAGE_MODALITIES,
    POLICY_PREVIEW_SEEDS,
    Algorithm,
    Control,
    Modality,
)
from aegis_gym.envs import BaseEnv
from aegis_gym.envs.wrappers import ObsPreviewEnvWrapper, innermost_env

from .bc_policy import Policy
from .goal_estimator import GOAL_POSE_STATE, GoalEstimator, LatchedGoalPose


class InferencePolicy(Protocol):
    """
    The policy as the preview and the evaluator run it: the observations to the actions. Any
    callable matches, e.g. the RL actor module or a lambda.
    """

    def __call__(self, obs: TensorDict, /) -> th.Tensor: ...


@runtime_checkable
class LatentPosePolicy(InferencePolicy, Protocol):
    """
    An `InferencePolicy` exposing its latent pose decoder: `latent_pose` [num_envs, 4] is the
    tee's planar pose predicted at the last call, None without the decoder.
    """

    latent_pose: th.Tensor | None


class PolicyPreviewRecorder:
    """
    Records the policy acting from the fixed `POLICY_PREVIEW_SEEDS` initial states into a single
    grid video (one tile per seed) and reports it to the ClearML "Debug Samples" of the task.
    The episodes run on the first environments of the given env; all the environments are reset
    afterwards, so it can be used between the training iterations.

    With the visual observations the tiles show the cameras as the network gets them (not
    augmented), otherwise the scene's overview preview camera.

    It reports to the current ClearML task, or to the given `report_task` (e.g. the training task
    of the evaluated checkpoints).
    """

    TITLE = "policy_preview"
    _CAMERA_SIDE = 160
    _GRID_COLS = 5
    _HOLD_LAST_FRAME_S = 1.0
    _OUTCOME_COLORS: ClassVar[dict[str, tuple[int, int, int]]] = {  # RGB
        "success": (40, 200, 40),
        "time_outs": (230, 190, 30),
    }
    _OUTCOME_COLOR_OTHER = (220, 50, 50)

    def __init__(self, env: BaseEnv, out_dir: Path, report_task: Task | None = None):
        self._env = env.unwrapped
        self._report_task = report_task
        self._out_dir = Path(out_dir)
        self._logger = get_logger("PolicyPreview")
        self._num_envs = min(env.num_envs, len(POLICY_PREVIEW_SEEDS))
        self._seeds = POLICY_PREVIEW_SEEDS[: self._num_envs]
        self._camera_modalities: list[Modality] = (
            [m for m in IMAGE_MODALITIES if m in self._env.available_modalities]
            if self._env.has_camera_observations()
            else []
        )
        self._series = "camera_inputs" if self._camera_modalities else "preview"

    def is_available(self) -> bool:
        return bool(self._camera_modalities) or self._env.is_preview_available()

    def record(self, policy: InferencePolicy, iteration: int) -> dict[str, float]:
        """Records the preview, reports it to ClearML and returns its metrics."""
        if not self.is_available():
            raise RuntimeError("The policy preview isn't available, see `--record`.")
        self._out_dir.mkdir(parents=True, exist_ok=True)
        video_path = self._out_dir / f"policy_preview_{iteration:06d}.webm"
        self._logger.info(
            f"Recording the policy preview of {self._num_envs} seeds into {video_path}"
        )

        with th.inference_mode():
            with self._env.nominal_domain():
                metrics = self._run_episodes(policy=policy, video_path=video_path)
            self._env.reset()

        self._report(video_path=video_path, metrics=metrics, iteration=iteration)
        return metrics

    def _run_episodes(
        self, policy: InferencePolicy, video_path: Path
    ) -> dict[str, float]:
        env = self._env
        n = self._num_envs
        env.reset()
        obs = env.reset_seeded(
            envs_idx=th.arange(n, device=env.device), seeds=self._seeds
        )

        policy_dt = env.get_policy_dt()
        fps = max(1, round(1 / policy_dt))
        max_steps = int(env.max_episode_length) + 1

        active = np.ones(n, dtype=bool)
        outcomes: list[str | None] = [None] * n
        returns = np.zeros(n)
        lengths = np.zeros(n, dtype=int)
        frames = self._render_frames()

        progress = tqdm(
            total=max_steps, desc=f"Policy preview ({n} seeds)", unit="step"
        )
        with progress, _open_video_writer(video_path, fps=fps) as writer:
            writer.append_data(
                self._compose(frames, outcomes, returns, lengths, policy_dt)
            )
            for _ in range(max_steps):
                actions = policy(obs)
                obs, rewards, dones, extras = env.step(actions)

                rewards_np = rewards[:n].cpu().numpy()
                dones_np = dones[:n].cpu().numpy().astype(bool)
                returns[active] += rewards_np[active]
                lengths[active] += 1

                new_frames = self._render_frames()
                for i in np.flatnonzero(active & dones_np):
                    outcomes[i] = self._classify_outcome(extras, i)
                active &= ~dones_np
                frames[active] = new_frames[active]

                progress.update()
                progress.set_postfix(
                    done=f"{n - active.sum()}/{n}",
                    success=sum(o == "success" for o in outcomes),
                )

                writer.append_data(
                    self._compose(frames, outcomes, returns, lengths, policy_dt)
                )
                if not active.any():
                    break

            last = self._compose(frames, outcomes, returns, lengths, policy_dt)
            for _ in range(round(self._HOLD_LAST_FRAME_S * fps)):
                writer.append_data(last)

        return {
            "success_rate": float(np.mean([o == "success" for o in outcomes])),
            "mean_return": float(returns.mean()),
            "mean_episode_length_s": float(lengths.mean() * policy_dt),
        }

    def _render_frames(self) -> np.ndarray:
        """[n, H, W, 3] uint8 RGB frames of the preview envs."""
        if not self._camera_modalities:
            return self._env.render_preview().cpu().numpy()

        obs = self._env.get_modality_observations(self._camera_modalities)
        frames = []
        for i in range(self._num_envs):
            images = []
            for modality in self._camera_modalities:
                img = ObsPreviewEnvWrapper.camera_obs_to_image(
                    obs[modality.value][i],
                    max_side=self._CAMERA_SIDE,
                    interpolation=cv2.INTER_NEAREST,
                )
                name = _camera_label(modality)
                (text_w, _), _ = cv2.getTextSize(
                    name, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1
                )
                _put_text(img, name, (img.shape[1] - text_w - 6, 14), scale=0.35)
                images.append(img)
            frames.append(np.hstack(images))
        return np.stack(frames)

    @staticmethod
    def _classify_outcome(extras: dict, env_idx: int) -> str:
        """Name of the flag in `extras` that ended the episode of the `env_idx`."""

        def is_set(key: str) -> bool:
            value = extras.get(key)
            return isinstance(value, th.Tensor) and bool(value[env_idx])

        for key in ("success", "time_outs"):
            if is_set(key):
                return key
        for key, value in extras.items():
            if isinstance(value, th.Tensor) and value.dtype == th.bool and is_set(key):
                return key
        return "terminated"

    def _compose(
        self,
        frames: np.ndarray,
        outcomes: list[str | None],
        returns: np.ndarray,
        lengths: np.ndarray,
        policy_dt: float,
    ) -> np.ndarray:
        """Arranges the [n, H, W, 3] frames into a labelled grid image."""
        n, height, width, _ = frames.shape
        cols = min(self._GRID_COLS, n)
        rows = math.ceil(n / cols)
        grid = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)
        for i in range(n):
            tile = np.ascontiguousarray(frames[i])
            self._draw_labels(
                tile, self._seeds[i], outcomes[i], returns[i], lengths[i] * policy_dt
            )
            row, col = divmod(i, cols)
            grid[row * height : (row + 1) * height, col * width : (col + 1) * width] = (
                tile
            )
        return grid

    def _draw_labels(
        self,
        tile: np.ndarray,
        seed: int,
        outcome: str | None,
        ret: float,
        time_s: float,
    ) -> None:
        height, width, _ = tile.shape
        _put_text(tile, f"seed {seed}", (8, 20), scale=0.5)
        _put_text(tile, f"t={time_s:4.1f}s  R={ret:7.2f}", (8, height - 10), scale=0.45)
        if outcome is None:
            return
        color = self._OUTCOME_COLORS.get(outcome, self._OUTCOME_COLOR_OTHER)
        label = "TIMEOUT" if outcome == "time_outs" else outcome.upper()
        cv2.rectangle(tile, (0, 0), (width - 1, height - 1), color, 4)
        _put_text(tile, label, (8, 44), scale=0.6, color=color, thickness=2)

    def _report(
        self, video_path: Path, metrics: dict[str, float], iteration: int
    ) -> None:
        self._logger.info(
            f"Policy preview (iteration {iteration}): "
            + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items())
        )
        task = self._report_task or Task.current_task()
        if task is None:
            self._logger.warning("No ClearML task, the preview is only saved locally.")
            return
        clearml_logger = task.get_logger()
        clearml_logger.report_media(
            title=self.TITLE,
            series=self._series,
            iteration=iteration,
            local_path=str(video_path),
        )
        for name, value in metrics.items():
            clearml_logger.report_scalar(
                title=self.TITLE, series=name, value=value, iteration=iteration
            )


def _camera_label(modality: Modality) -> str:
    """Short camera name, e.g. `tool_left`."""
    return modality.name.lower().removeprefix("camera_").removesuffix("_rgb")


class VisualBCPolicy(LatentPosePolicy):
    """
    The BC student, acting on (camera images, `state_obs`), as a `LatentPosePolicy`. A student
    with a memory keeps its state between the calls, reset per env at the first step of an episode
    (`episode_length_buf == 0`, also after the seeded resets). `latent_pose` is in the student's
    `latent_pose_frame` ("world" or "goal"). With a `goal_estimator` the state term `goal_pose` is read
    from the scene camera and latched over the episode, the true goal isn't used.
    """

    def __init__(
        self,
        env: BaseEnv,
        bc_policy: Policy,
        state_obs: list[str],
        augment_images: bool = False,
        goal_estimator: GoalEstimator | None = None,
    ):
        if goal_estimator is not None and GOAL_POSE_STATE not in state_obs:
            raise ValueError(
                f"The goal estimator replaces the state term `{GOAL_POSE_STATE}`, not in {state_obs}."
            )
        self._goal = LatchedGoalPose(goal_estimator) if goal_estimator else None
        self._image_source = env if augment_images else innermost_env(env)
        self._env = innermost_env(env)
        self._student = bc_policy
        self._state_obs = state_obs
        self._cameras = tuple(getattr(bc_policy, "image_modalities", IMAGE_MODALITIES))
        if (
            goal_estimator is not None
            and Modality.CAMERA_SCENE_RGB not in self._cameras
        ):
            raise ValueError("The goal estimator needs the student's scene camera.")
        self._has_memory = bc_policy.has_memory
        self._has_decoder = bc_policy.latent_pose_head is not None
        self.latent_pose_frame = getattr(bc_policy, "latent_pose_frame", "world")
        self._memory_state = None
        self.latent_pose: th.Tensor | None = None

    def __call__(self, _obs: TensorDict) -> th.Tensor:
        images = self._image_source.get_modality_observations(modalities=self._cameras)
        rgb = th.cat([images[m] for m in self._cameras], dim=1).float()
        state = self._get_state(images)
        latent = None
        if self._has_memory:
            if self._memory_state is None:
                self._memory_state = self._student.initial_memory_state(rgb.shape[0])
            step = self._student.step(
                rgb,
                state,
                self._memory_state,
                episode_starts=self._env.episode_length_buf == 0,
                **({"return_latent": True} if self._has_decoder else {}),
            )
            actions, self._memory_state = step[:2]
            latent = step[2] if self._has_decoder else None
        elif self._has_decoder:
            actions, latent = self._student.forward_with_latent(rgb, state)
        else:
            actions = self._student(rgb, state)
        if latent is not None:
            self.latent_pose = self._student.predict_latent_pose(latent)
        return actions

    def _get_state(self, images: TensorDict) -> th.Tensor:
        """The `state_obs`, with the goal read from the (augmented) scene image if there is an estimator."""
        if self._goal is None:
            return self._env.get_state_obs(self._state_obs)
        goal = self._goal(
            images[Modality.CAMERA_SCENE_RGB].float(),
            episode_starts=self._env.episode_length_buf == 0,
        )
        return th.cat(
            [
                goal if name == GOAL_POSE_STATE else self._env.get_state_obs([name])
                for name in self._state_obs
            ],
            dim=-1,
        )

    def fusion_stats(self) -> dict[str, float]:
        """The student's gPoE statistics of the last step (`Policy.fusion_stats()`), {} without."""
        stats = getattr(self._student, "fusion_stats", None)
        return stats() if stats is not None else {}


def make_visual_bc_policy(
    env: BaseEnv,
    bc_policy: Policy,
    state_obs: list[str],
    augment_images: bool = False,
    goal_estimator: GoalEstimator | None = None,
) -> VisualBCPolicy:
    """
    Adapts the BC student to the preview's call (`VisualBCPolicy`). The images come from the
    innermost env, or through the `env`'s wrappers with `augment_images` (e.g. the
    `VisionAugEnvWrapper`). `goal_estimator`: reads the `goal_pose` state term from the images.
    """
    return VisualBCPolicy(
        env=env,
        bc_policy=bc_policy,
        state_obs=state_obs,
        augment_images=augment_images,
        goal_estimator=goal_estimator,
    )


def preview_iteration(algorithm: Algorithm, checkpoint_iter: int) -> int:
    """
    The training iteration of the preview of the `model_<checkpoint_iter>` checkpoint, the one its
    scalars are logged at: RL saves `model_<it>` at the iteration `it`, BC saves `model_<it + 1>`
    after the (0-based) iteration `it`.
    """
    if algorithm == Algorithm.BC:
        return max(checkpoint_iter - 1, 0)
    return checkpoint_iter


def get_preview_target_task(args: LaunchArgs) -> Task:
    """The ClearML training task whose checkpoints are previewed (`--preview-checkpoints`)."""
    task_id = (
        args.load_rl_task_id if args.algorithm == Algorithm.RL else args.load_bc_task_id
    )
    if task_id is None:
        flag = (
            "--load-rl-task-id"
            if args.algorithm == Algorithm.RL
            else "--load-bc-task-id"
        )
        raise ValueError(
            f"`--preview-checkpoints` requires the training task, see `{flag}`."
        )
    if args.control_type != Control.SIM:
        raise ValueError("`--preview-checkpoints` is supported only in the simulation.")
    task = Task.get_task(task_id=task_id)
    # the published tasks are read-only, the server rejects their new events
    if task.get_status() == "published":
        raise ValueError(
            f"The ClearML task {task_id} is published, its Debug Samples can't be extended."
        )
    if not list_clearml_checkpoint_artifacts(task):
        raise FileNotFoundError(
            f"The ClearML task {task_id} has no `model_<N>` checkpoints, available artifacts: "
            f"{list(task.artifacts)}"
        )
    return task


def _put_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    """Text with a dark outline, readable on any background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)


# constant quality mode with the realtime speed, a 30 s preview encodes in ~1 s
_VP9_PARAMS = [
    *("-b:v", "0"),
    *("-crf", "40"),
    *("-deadline", "realtime"),
    *("-cpu-used", "8"),
    *("-row-mt", "1"),
]


def _open_video_writer(path: Path, fps: int):
    """
    WebM (VP9) video writer: about half the size of H.264 (MP4), and it plays natively in every
    browser, also in the Linux builds without the proprietary codecs.
    """
    # imageio's ffmpeg comes with the simulation dependencies
    import imageio.v2 as imageio

    return imageio.get_writer(
        str(path),
        format="FFMPEG",
        fps=fps,
        codec="libvpx-vp9",
        pixelformat="yuv420p",
        macro_block_size=16,
        ffmpeg_params=_VP9_PARAMS,
        ffmpeg_log_level="error",
    )
