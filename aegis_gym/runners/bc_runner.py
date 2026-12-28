import copy
import math
import re
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch as th
import torch.nn.functional as F
import torchvision.utils as vutils
from rsl_rl.utils.logger import Logger
from torch import nn

from aegis_gym.aux.action_squash import squash_actions
from aegis_gym.aux.logging import get_logger
from aegis_gym.config import ConfigManager
from aegis_gym.config.types import (
    IMAGE_MODALITIES,
    BaseCfg,
    BCCfg,
    CamerasSetup,
    ExpConfig,
    Modality,
)
from aegis_gym.envs import BaseEnv
from aegis_gym.envs.wrappers import innermost_env

from .base_runner import BasePolicyRunner
from .bc_policy import (
    ExperienceBuffer,
    MemoryState,
    Policy,
    PriorMemoryState,
    ResetLastLayerTarget,
    goal_planar_pose,
    latent_pose_errors,
    latent_pose_target,
    student_cameras,
)
from .console_progress import TrainingProgress, format_duration, format_report
from .latent_predictor import PredictorState
from .writer_cfg import resolve_log_writer_cfg

# the parts of a student that can be added to the checkpoint of the same student without them
_ADDED_MODULES = ("memory.", "predictor.")


def add_memory_to_checkpoint(
    checkpoint: dict[str, Any], policy: Policy
) -> dict[str, Any]:
    """
    The checkpoint of a memoryless student as one of `policy`, the same student with a residual memory
    and / or a latent predictor.

    The heads read the memory's output concatenated before the features (`ResidualMemory`), so their
    first layers get zero weights for it; the predictor's correction starts at zero: the student acts as
    before until the training uses them. The added modules keep their initial weights; the optimizer's
    moments are kept for the old weights (zeros for the widened ones).
    """
    has_memory_weights = any(k.startswith("memory.") for k in policy.state_dict())
    if has_memory_weights and not policy._cfg.memory.residual:
        raise ValueError("Adding a memory to a checkpoint needs memory.residual")
    new_state = policy.state_dict()
    memory_dim = policy.memory.output_dim - policy.memory.input_dim

    def widen(name: str, old: th.Tensor) -> th.Tensor:
        shape = new_state[name].shape
        if old.shape == shape:
            return old
        if old.dim() != 2 or shape != (old.shape[0], old.shape[1] + memory_dim):
            raise ValueError(
                f"Can't add the memory to '{name}': {tuple(old.shape)} -> {tuple(shape)} "
                "(the rest of the student has to be unchanged)"
            )
        return F.pad(old, (memory_dim, 0))

    converted = dict(checkpoint)
    added_weights = {k: v for k, v in new_state.items() if k.startswith(_ADDED_MODULES)}
    for key in ("model_state_dict", "raw_model_state_dict"):
        if key in checkpoint:
            old_weights = {k: widen(k, v) for k, v in checkpoint[key].items()}
            converted[key] = added_weights | old_weights

    optimizer = checkpoint["optimizer_state_dict"]
    names = [name for name, _ in policy.named_parameters()]
    old_names = [
        name
        for name in names
        if name in checkpoint["model_state_dict"] or not name.startswith(_ADDED_MODULES)
    ]
    (group,) = optimizer["param_groups"]
    if len(group["params"]) != len(old_names):
        raise ValueError("The optimizer's parameters don't match the student's")
    moments = {}
    for old_index, name in zip(group["params"], old_names, strict=True):
        if old_index in optimizer["state"]:
            moments[names.index(name)] = {
                key: widen(name, value) if value.dim() > 0 else value
                for key, value in optimizer["state"][old_index].items()
            }
    converted["optimizer_state_dict"] = {
        "state": moments,
        "param_groups": [{**group, "params": list(range(len(names)))}],
    }
    return converted


class BehaviorCloningRunner(BasePolicyRunner):
    """Multi-task behavior cloning with action prediction and object pose estimation"""

    # the teacher latent dim distilled into the student (H-gPoE-T), 0: off
    _latent_distill_dim: int = 0

    def __init__(
        self,
        env: BaseEnv,
        cfg: ExpConfig,
        teacher: nn.Module | None,
    ):
        super().__init__(env=env, cfg=cfg)

        # HACK(issue#111) overwrite RLCfg with BCCfg
        self.cfg_train: BCCfg = cfg.bc_cfg
        self._log_dir = cfg.logger_cfg.local_log_dir
        self._teacher = teacher
        self._extract_config()

        # TODO(issue#111) simplify config
        rsl_rl_bc_cfg = cfg.bc_cfg.as_dict()
        rsl_rl_bc_cfg.update(cfg.logger_cfg.as_dict())
        rsl_rl_bc_cfg["logger"] = resolve_log_writer_cfg(cfg.logger_cfg)
        self.logger = Logger(
            log_dir=str(self._log_dir),
            cfg=rsl_rl_bc_cfg,
            env_cfg=env.get_cfg_as_dict(),
            num_envs=env.num_envs,
            is_distributed=False,
            gpu_world_size=1,
            gpu_global_rank=0,
            device=str(self.device),
        )
        self.logger.init_logging_writer()

        # Training state
        self._current_iter = 0
        self._best_model_score: tuple[float, float] = (-math.inf, -math.inf)
        self._best_model_iter: int = -1

        self._setup_policy()
        print("\n=== POLICY ===")
        print(self._policy)

    def _executed(self, actions: th.Tensor) -> th.Tensor:
        """The actions as the env executes them (its `action_squash`)."""
        return squash_actions(
            actions, mode=self._action_squash, beta=self._action_squash_beta
        )

    def _extract_config(self) -> None:
        self._num_steps_per_env = self.cfg_train.num_steps_per_env
        self._use_teacher_mixing = self.cfg_train.use_teacher_mixing
        self._clip_teacher_actions = self.cfg_train.clip_teacher_actions
        # how the env squashes the executed actions; with "softclip" the labels are the teacher's raw
        # actions (the student regresses u, the env squashes what it executes)
        base_env = getattr(self.env, "unwrapped", self.env)
        self._action_squash = getattr(base_env, "action_squash", "clip")
        self._action_squash_beta = getattr(base_env, "action_squash_beta", 5.0)
        self._state_obs = self.cfg_train.policy.state_obs
        self._memory_cfg = self.cfg_train.policy.memory
        self._memory_state: MemoryState | None = None
        if (
            self.cfg_train.policy.action_rate_loss_weight > 0
            and self._memory_cfg.type == "none"
        ):
            raise ValueError(
                "`action_rate_loss_weight` needs the steps in time order: a memory (identity included)"
            )
        get_logger("BCRunner").info(
            f"Student inputs {self._state_obs}, clipped teacher labels "
            f"{self._clip_teacher_actions}, image buffer {self.cfg_train.image_buffer_dtype}, "
            f"memory {self._memory_cfg.type}"
            + (
                ""
                if self._memory_cfg.type == "none"
                else f" (residual {self._memory_cfg.residual}, chunks of "
                f"{self._memory_cfg.sequence_length} + burn-in {self._memory_cfg.burn_in})"
            )
        )

        encoder_type = self.cfg_train.policy.encoder_type
        self._enable_recon = encoder_type == "autoencoder"

        self._save_recons = self.cfg_train.save_recons
        self._save_recon_freq = self.cfg_train.save_recon_freq
        if self.cfg_train.lr_schedule not in ("constant", "cosine"):
            raise ValueError(
                f"Unknown lr_schedule `{self.cfg_train.lr_schedule}`; use 'constant' or 'cosine'."
            )
        if not (
            0.0 <= self.cfg_train.min_learning_rate <= self.cfg_train.learning_rate
        ):
            raise ValueError(
                f"min_learning_rate ({self.cfg_train.min_learning_rate}) must be in "
                f"[0, learning_rate ({self.cfg_train.learning_rate})]."
            )
        if not (0.0 <= self.cfg_train.ema_decay < 1.0):
            raise ValueError(
                f"ema_decay ({self.cfg_train.ema_decay}) must be in [0.0, 1.0)."
            )
        self._reset_last_layer_cfg = self._resolve_reset_last_layer_cfg(
            interval=self.cfg_train.reset_last_layer_weights_interval,
            part=self.cfg_train.reset_last_layer_weights_part,
        )

    def _setup_policy(self) -> None:
        match self.env.get_cameras_setup():
            case CamerasSetup.DEFAULT:
                num_cameras = 3
            case CamerasSetup.SCENE_DUAL:
                num_cameras = 2
            case _:
                raise ValueError(f"Wrong camera setup: {self.env.get_cameras_setup()}")
        if self.cfg_train.policy.cameras:
            num_cameras = len(student_cameras(self.cfg_train.policy))

        rgb_shape = (num_cameras * 3, self.env.image_height, self.env.image_width)
        action_dim = self.env.num_actions

        # TODO(issue#111) simplify config
        cfg = ConfigManager.get_config()
        im_w, im_h = cfg.env_cfg.image_resolution

        state_obs_dims = {
            name: self.env.get_state_obs([name]).shape[-1] for name in self._state_obs
        }
        state_dim = sum(state_obs_dims.values())

        # Multi-task policy with action and pose heads
        self._policy = Policy(
            cfg_policy=self.cfg_train.policy,
            action_dim=action_dim,
            state_obs_dim=state_dim,
            num_cameras=num_cameras,
            image_height=im_h,
            image_width=im_w,
            device=self.device,
            state_obs_dims=state_obs_dims,
        )

        self._latent_distill_dim = self._resolve_latent_distill()
        # the latent predictor's targets are stored only for the training (with a teacher)
        self._store_clean_latents = (
            self._policy.predictor is not None and self._teacher is not None
        )

        # Initialize optimizer
        self._optimizer = th.optim.Adam(
            self._policy.parameters(), lr=self.cfg_train.learning_rate
        )
        self._ema_steps = 0
        self._ema_policy: nn.Module | None = None
        if self.cfg_train.ema_decay > 0.0:
            self._ema_policy = copy.deepcopy(self._policy).to(self.device).eval()
            for p in self._ema_policy.parameters():
                p.requires_grad_(False)

        # Experience buffer with pose data
        buffer_args = {
            "num_envs": self.env.num_envs,
            "max_size": self.cfg_train.buffer_size,
            "img_shape": rgb_shape,
            "state_dim": state_dim,
            "action_dim": action_dim,
            "dtype": self._policy.dtype,
            "image_dtype": _IMAGE_BUFFER_DTYPES[self.cfg_train.image_buffer_dtype],
            "teacher_latent_dim": self._latent_distill_dim,
            "clean_latent_dim": (
                self._policy.memory.input_dim if self._store_clean_latents else 0
            ),
        }
        self._check_buffer_fits(ExperienceBuffer.estimate_bytes(**buffer_args))
        self._buffer = ExperienceBuffer(device=str(self.device), **buffer_args)

    def _resolve_latent_distill(self) -> int:
        """
        The teacher latent dim distilled into the student (H-gPoE-T), 0 when off or without a
        teacher (e.g. an evaluation).
        """
        if self.cfg_train.policy.latent_distill_weight <= 0.0 or self._teacher is None:
            return 0
        teacher_cfg = getattr(self._teacher, "gpoe_cfg", None)
        if teacher_cfg is None or not hasattr(self._teacher, "latent_distribution"):
            raise ValueError(
                "latent_distill_weight needs a (g)PoE teacher (aegis_gym.runners.gpoe_actor:"
                f"GPoEMLPModel), got {type(self._teacher).__name__}"
            )
        multimodal = self.cfg_train.policy.multimodal
        if multimodal.fusion not in ("poe", "gpoe"):
            raise ValueError(
                f"latent_distill_weight needs the multimodal poe / gpoe fusion, got {multimodal.fusion!r}"
            )
        if self._policy.has_memory:
            raise ValueError("latent_distill_weight is supported without a memory only")
        if multimodal.latent_dim != teacher_cfg.latent_dim:
            raise ValueError(
                f"The student's multimodal.latent_dim {multimodal.latent_dim} must equal the "
                f"teacher's gpoe latent_dim {teacher_cfg.latent_dim}"
            )
        logger = get_logger("BCRunner")
        logger.info(
            f"H-gPoE-T: the teacher latent ({teacher_cfg.latent_dim} dims) distilled with "
            f"weight {self.cfg_train.policy.latent_distill_weight}"
        )
        return teacher_cfg.latent_dim

    def _check_update_fits(self) -> None:
        """
        One forward and backward pass on a dummy mini-batch of the size a full buffer gives, so a
        GPU too small for the updates fails now, not after the buffer has filled up (~20 it).
        """
        if self.device.type != "cuda":
            return
        logger = get_logger("BCRunner")
        gb = 1024**3
        batch_size = (
            self.cfg_train.buffer_size
            * self.env.num_envs
            // self.cfg_train.num_mini_batches
        )
        # with a memory: the chunks of the trained steps, each with its burn-in steps before
        memory = self._memory_cfg
        num_chunks = math.ceil(batch_size / memory.sequence_length)
        lead = (
            (memory.burn_in + memory.sequence_length, num_chunks)
            if self._policy.has_memory
            else (batch_size,)
        )

        def zeros(*shape: int) -> th.Tensor:
            return th.zeros(*lead, *shape, dtype=self._policy.dtype, device=self.device)

        batch = {
            "rgb_obs": zeros(*self._buffer.img_shape),
            "robot_pose": zeros(self._buffer.state_dim),
            "executed_actions": zeros(self._buffer.action_dim),
            "rewards": zeros(),
            "contacts": zeros(),
        }
        # the dummy batch must not move the BatchNorm statistics
        state = copy.deepcopy(self._policy.state_dict())
        th.cuda.reset_peak_memory_stats(self.device)
        try:
            if self._policy.has_memory:
                starts = th.zeros(lead, dtype=th.bool, device=self.device)
                actions, latent = self._policy.sequence(
                    batch["rgb_obs"],
                    batch["robot_pose"],
                    starts,
                    memory.burn_in,
                    return_latents=True,
                    executed_actions=batch["executed_actions"],
                )
                if self._policy.predictor is not None:
                    self._policy.clean_latent_loss(th.zeros_like(latent))
                world_model = self._policy.world_model_losses(
                    batch["executed_actions"][memory.burn_in :],
                    batch["rewards"][memory.burn_in :],
                    starts[memory.burn_in :],
                )
                latent = latent.flatten(0, 1)
                batch = {k: v[memory.burn_in :].flatten(0, 1) for k, v in batch.items()}
            else:
                actions, latent = self._policy.forward_with_latent(
                    batch["rgb_obs"], batch["robot_pose"]
                )
            loss = actions.sum()
            dist = self._policy.predict_latent_pose_dist(latent)
            if dist is not None:
                loss = loss + sum(x.sum() for x in dist if x is not None)
            pred_contact = self._policy.predict_contact(latent)
            if pred_contact is not None:
                loss = loss + pred_contact.sum()
            for pred_pose in self._policy.predict_pose(batch["rgb_obs"]):
                loss = loss + pred_pose.sum()
            loss = loss + self._compute_recon_loss(batch)[0]
            expert_kl = self._policy.expert_kl()
            if expert_kl is not None:
                loss = loss + expert_kl
            if self._latent_distill_dim:
                teacher = zeros(self._latent_distill_dim)
                loss = loss + self._policy.latent_distill_kl(teacher, teacher)
            if self._policy.has_memory:
                loss = loss + sum(
                    world_model.values(), th.tensor(0.0, device=self.device)
                )
            loss.backward()
        except th.cuda.OutOfMemoryError as e:
            free, total = th.cuda.mem_get_info(self.device)
            raise RuntimeError(
                f"A full mini-batch ({batch_size} trained samples = buffer_size "
                f"{self.cfg_train.buffer_size} x {self.env.num_envs} envs / num_mini_batches "
                f"{self.cfg_train.num_mini_batches}) doesn't fit into the GPU ({total / gb:.1f} "
                "GB). Use fewer envs, a smaller `buffer_size` or more `num_mini_batches`."
            ) from e
        finally:
            self._optimizer.zero_grad(set_to_none=True)
            self._policy.load_state_dict(state)
        peak = th.cuda.max_memory_allocated(self.device)
        free, total = th.cuda.mem_get_info(self.device)
        logger.info(
            f"Update check: a full mini-batch of {batch_size} samples peaks at {peak / gb:.1f} GB "
            f"of tensors; GPU in use {(total - free) / gb:.1f} of {total / gb:.1f} GB"
        )
        th.cuda.empty_cache()

    def _check_buffer_fits(self, buffer_bytes: int) -> None:
        """Fails before the allocation if the buffer can't fit into the free GPU memory."""
        logger = get_logger("BCRunner")
        gb = 1024**3
        if self.device.type != "cuda":
            logger.info(f"Experience buffer: {buffer_bytes / gb:.2f} GB")
            return
        free, total = th.cuda.mem_get_info(self.device)
        logger.info(
            f"Experience buffer: {buffer_bytes / gb:.2f} GB; GPU free {free / gb:.1f} of "
            f"{total / gb:.1f} GB"
        )
        if buffer_bytes > free * _BUFFER_MAX_FREE_SHARE:
            raise RuntimeError(
                f"The experience buffer needs {buffer_bytes / gb:.2f} GB, but only "
                f"{free / gb:.1f} GB of GPU memory is free (at most "
                f"{_BUFFER_MAX_FREE_SHARE:.0%} of it for the buffer, the rest is for the "
                "training). Lower `buffer_size` or the number of envs, or set "
                "`image_buffer_dtype: uint8`."
            )

    def learn(
        self,
        num_learning_iterations: int,
        init_at_random_ep_len: bool = False,
        preview: Callable[[int], dict[str, float]] | None = None,
        preview_interval: int = 0,
        evaluate: Callable[[int], dict[str, float]] | None = None,
        eval_interval: int = 0,
    ) -> None:
        self._buffer.clear()
        self._memory_state = None
        self._check_update_fits()
        use_preview = preview is not None and preview_interval > 0
        use_eval = evaluate is not None and eval_interval > 0

        start_iter = self._current_iter
        end_iter = start_iter + num_learning_iterations
        progress = TrainingProgress(start_iter=start_iter, end_iter=end_iter)
        for it in range(start_iter, end_iter):
            progress.start_iteration(it)
            self._apply_lr_schedule(it=it, total_iters=end_iter)
            # Collect experience
            start_time = time.time()
            bc_stats = self._collect_with_rl_teacher()
            end_time = time.time()
            forward_time = end_time - start_time

            # Training steps for both action and pose prediction
            total_action_loss = th.tensor(0.0, device=self.device)
            total_pose_loss = th.tensor(0.0, device=self.device)
            total_recon_loss = th.tensor(0.0, device=self.device)
            total_pose_pos_err = 0.0
            total_pose_rot_err = 0.0
            total_latent_pose_loss = th.tensor(0.0, device=self.device)
            total_latent_pose_pos_err = 0.0
            total_latent_pose_yaw_err = 0.0
            total_latent_pose_std = 0.0
            total_expert_pose_loss = th.tensor(0.0, device=self.device)
            expert_pose_err: dict[str, float] = {}
            expert_pose_err_counts: dict[str, int] = {}
            total_contact_loss = th.tensor(0.0, device=self.device)
            contact_sums = dict.fromkeys(
                ("contact_accuracy", "contact_recall", "contact_rate"), 0.0
            )
            total_expert_kl = th.tensor(0.0, device=self.device)
            total_expert_kl_loss = th.tensor(0.0, device=self.device)
            total_world_model_loss = th.tensor(0.0, device=self.device)
            total_action_rate_loss = th.tensor(0.0, device=self.device)
            total_latent_distill_kl = th.tensor(0.0, device=self.device)
            total_action_rate = 0.0
            world_model_sums: dict[str, float] = {}
            fusion_sums: dict[str, float] = {}
            num_batches = 0
            last_recons = None
            last_batch = None

            start_time = time.time()
            for batch in self._training_batches():
                # Forward pass for both action and pose prediction
                if self._policy.has_memory:
                    pred_action, latent, batch = self._predict_chunk_actions(batch)
                else:
                    pred_action, latent = self._policy.forward_with_latent(
                        batch["rgb_obs"], batch["robot_pose"]
                    )
                pred_poses = self._policy.predict_pose(batch["rgb_obs"])
                expert_pose_loss = th.tensor(0.0, device=self.device)
                if getattr(self._policy, "expert_pose_heads", None) is not None:
                    goals = batch["goal_poses"] if self._decoder_in_goal_frame else None
                    target = latent_pose_target(batch["object_poses"], goals)
                    expert_preds = self._policy.predict_expert_poses(
                        tuple(target.shape[:-1])
                    )
                    presence = getattr(self._policy, "_last_presence", None) or {}
                    per_expert_losses = []
                    for name, p in expert_preds.items():
                        mask = presence.get(name)
                        if mask is not None:
                            keep = mask.reshape(target.shape[:-1]).to(p.dtype)
                            denom = keep.sum()
                            if denom == 0:
                                continue
                            mse = (p - target).square().mean(dim=-1)
                            per_expert_losses.append((mse * keep).sum() / denom)
                            err, _ = latent_pose_errors(
                                p.detach(), batch["object_poses"], goals
                            )
                            mean_err_cm = 100.0 * ((err * keep).sum() / denom).item()
                        else:
                            per_expert_losses.append(F.mse_loss(p, target))
                            err, _ = latent_pose_errors(
                                p.detach(), batch["object_poses"], goals
                            )
                            mean_err_cm = 100.0 * err.mean().item()
                        key = f"expert_pose_err_cm_{name}"
                        expert_pose_err[key] = (
                            expert_pose_err.get(key, 0.0) + mean_err_cm
                        )
                        expert_pose_err_counts[key] = (
                            expert_pose_err_counts.get(key, 0) + 1
                        )
                    if per_expert_losses:
                        expert_pose_loss = (
                            self.cfg_train.policy.expert_pose_loss_weight
                            * th.stack(per_expert_losses).mean()
                        )
                latent_pose_loss = th.tensor(0.0, device=self.device)
                dist = self._policy.predict_latent_pose_dist(latent)
                pred_latent_pose = None if dist is None else dist[0]
                if pred_latent_pose is not None:
                    goals = batch["goal_poses"] if self._decoder_in_goal_frame else None
                    target = latent_pose_target(batch["object_poses"], goals)
                    log_var = dist[1]
                    if log_var is None:
                        decoder_loss = F.mse_loss(pred_latent_pose, target)
                    else:
                        decoder_loss = F.gaussian_nll_loss(
                            pred_latent_pose, target, log_var.exp(), full=False
                        )
                        total_latent_pose_std += (
                            log_var.detach().mul(0.5).exp().mean().item()
                        )
                    latent_pose_loss = (
                        self.cfg_train.policy.latent_pose_loss_weight * decoder_loss
                    )
                    pos_err, yaw_err = latent_pose_errors(
                        pred_latent_pose.detach(), batch["object_poses"], goals
                    )
                    total_latent_pose_pos_err += pos_err.mean().item()
                    total_latent_pose_yaw_err += yaw_err.mean().item()

                contact_loss = th.tensor(0.0, device=self.device)
                pred_contact = self._policy.predict_contact(latent)
                if pred_contact is not None:
                    contacts = batch["contacts"]
                    contact_loss = self.cfg_train.policy.contact_loss_weight * (
                        F.binary_cross_entropy_with_logits(pred_contact, contacts)
                    )
                    for name, value in _contact_stats(
                        pred_contact.detach(), contacts
                    ).items():
                        contact_sums[name] += value

                # Compute action prediction loss
                action_loss = F.mse_loss(pred_action, batch["actions"])

                # the multimodal fusion's experts: their KL to N(0, I), weighted into the loss
                expert_kl_loss = th.tensor(0.0, device=self.device)
                expert_kl = self._policy.expert_kl()
                if expert_kl is not None:
                    expert_kl_loss = (
                        self.cfg_train.policy.multimodal.kl_weight * expert_kl
                    )
                    total_expert_kl += expert_kl.detach()
                    for name, value in self._policy.fusion_stats().items():
                        fusion_sums[name] = fusion_sums.get(name, 0.0) + value

                latent_distill_loss = th.tensor(0.0, device=self.device)
                if self._latent_distill_dim:
                    teacher_mean, teacher_log_var = batch["teacher_latents"].chunk(
                        2, dim=-1
                    )
                    latent_distill_kl = self._policy.latent_distill_kl(
                        teacher_mean, teacher_log_var
                    )
                    latent_distill_loss = (
                        self.cfg_train.policy.latent_distill_weight * latent_distill_kl
                    )
                    total_latent_distill_kl += latent_distill_kl.detach()

                # Compute pose estimation loss (position + orientation)
                pose_loss = th.tensor(0.0, device=self.device)
                for pred_pose in pred_poses:
                    pose_loss += self._compute_pose_loss(
                        pred_pose, batch["object_poses"]
                    )
                if pred_poses:
                    # in physical units, the loss mixes meters with the quaternion distance
                    pos_err, rot_err = _pose_errors(
                        th.stack([p.detach() for p in pred_poses]),
                        batch["object_poses"],
                    )
                    total_pose_pos_err += pos_err
                    total_pose_rot_err += rot_err

                recon_loss, recons = self._compute_recon_loss(batch)
                if recons is not None:
                    last_recons = recons
                    last_batch = batch

                world_model_loss = th.tensor(0.0, device=self.device)
                if self._policy.has_memory:
                    world_model_loss = self._weighted_world_model_loss()
                    for name, value in self._world_model_losses.items():
                        world_model_sums[name] = (
                            world_model_sums.get(name, 0.0) + value.item()
                        )

                action_rate_loss = th.tensor(0.0, device=self.device)
                if self._policy.has_memory:
                    total_action_rate += self._action_rate.item()
                    action_rate_loss = (
                        self.cfg_train.policy.action_rate_loss_weight
                        * self._action_rate
                    )

                # Combined loss with weights
                total_loss = (
                    action_loss
                    + pose_loss
                    + recon_loss
                    + latent_pose_loss
                    + contact_loss
                    + expert_kl_loss
                    + world_model_loss
                    + expert_pose_loss
                    + action_rate_loss
                    + latent_distill_loss
                )

                # Backward pass
                self._optimizer.zero_grad()
                total_loss.backward()
                th.nn.utils.clip_grad_norm_(
                    self._policy.parameters(), self.cfg_train.max_grad_norm
                )
                self._optimizer.step()
                self._update_ema()

                total_action_loss += action_loss.detach()
                total_pose_loss += pose_loss.detach()
                total_recon_loss += recon_loss.detach()
                total_latent_pose_loss += latent_pose_loss.detach()
                total_expert_pose_loss += expert_pose_loss.detach()
                total_contact_loss += contact_loss.detach()
                total_expert_kl_loss += expert_kl_loss.detach()
                total_world_model_loss += world_model_loss.detach()
                total_action_rate_loss += action_rate_loss.detach()
                num_batches += 1

            self._save_reconstructions(batch=last_batch, recons=last_recons, it=it)

            end_time = time.time()
            backward_time = end_time - start_time

            # Compute average losses
            if num_batches == 0:
                raise ValueError("No batches collected")
            if self._policy.use_pose_head:
                bc_stats["pose_pos_err_cm"] = 100 * total_pose_pos_err / num_batches
                bc_stats["pose_rot_err_deg"] = math.degrees(
                    total_pose_rot_err / num_batches
                )
            if self._policy.latent_pose_head is not None:
                bc_stats["latent_pose_pos_err_cm"] = (
                    100 * total_latent_pose_pos_err / num_batches
                )
                bc_stats["latent_pose_yaw_err_deg"] = math.degrees(
                    total_latent_pose_yaw_err / num_batches
                )
                if self._policy.latent_pose_variational:
                    bc_stats["latent_pose_std"] = total_latent_pose_std / num_batches
            for name, value in expert_pose_err.items():
                bc_stats[name] = value / expert_pose_err_counts[name]

            if self._policy.contact_head is not None:
                for name, value in contact_sums.items():
                    bc_stats[name] = value / num_batches

            for name, value in world_model_sums.items():
                bc_stats[f"world_model_{name}"] = value / num_batches

            if self._policy.has_memory:
                bc_stats["action_rate"] = total_action_rate / num_batches

            if self._latent_distill_dim:
                bc_stats["latent_distill_kl"] = (
                    total_latent_distill_kl.item() / num_batches
                )

            if self._policy.multimodal is not None and fusion_sums:
                bc_stats["expert_kl"] = total_expert_kl.item() / num_batches
                for name, value in fusion_sums.items():
                    bc_stats[f"fusion_{name}"] = value / num_batches

            if self.logger is not None:
                self._log_metrics(
                    it=it,
                    avg_action_loss=total_action_loss / num_batches,
                    avg_pose_loss=total_pose_loss / num_batches,
                    avg_recon_loss=total_recon_loss / num_batches,
                    avg_latent_pose_loss=total_latent_pose_loss / num_batches,
                    avg_expert_pose_loss=total_expert_pose_loss / num_batches,
                    avg_contact_loss=total_contact_loss / num_batches,
                    avg_expert_kl_loss=total_expert_kl_loss / num_batches,
                    avg_world_model_loss=total_world_model_loss / num_batches,
                    avg_action_rate_loss=total_action_rate_loss / num_batches,
                    current_lr=self._optimizer.param_groups[0]["lr"],
                    fps=(self._num_steps_per_env * self.env.num_envs) / (forward_time),
                    forward_time=forward_time,
                    backward_time=backward_time,
                    bc_stats=bc_stats,
                    progress=progress,
                )

            self._current_iter = it + 1

            # Save checkpoints periodically
            if self.logger is not None and (it + 1) % self.cfg_train.save_freq == 0:
                ckpt_path = Path(self._log_dir) / f"checkpoint_{it + 1:04d}.pt"
                self.save(ckpt_path)
                if self.logger is not None:
                    self.logger.save_model(path=str(ckpt_path), it=it + 1)

            # Save the best model, by the student alone (evaluation or preview) if available
            if self.logger is not None and (use_eval or use_preview):
                preview_due = (
                    use_preview
                    and (it + 1) % preview_interval == 0
                    and it + 1 < end_iter
                )
                eval_due = use_eval and (
                    (it + 1) % eval_interval == 0 or it + 1 == end_iter
                )
                if preview_due:
                    metrics = preview(it)
                    if not use_eval:
                        self._update_best_model(
                            it, score=(metrics["success_rate"], metrics["mean_return"])
                        )
                if eval_due:
                    metrics = evaluate(it)
                    self._update_best_model(
                        it, score=(metrics["success_rate"], metrics["mean_return"])
                    )
                if preview_due or eval_due:
                    self._discard_interrupted_episodes()
            elif self.logger is not None and len(self.logger.rewbuffer) > 0:
                mean_reward = statistics.mean(self.logger.rewbuffer)
                self._update_best_model(it, score=(-1.0, mean_reward))

            # The last layer reset should be done AFTER saving a checkpoint
            self._maybe_reset_last_layer_weights(it)

        if self.logger is not None and self._best_model_iter >= 0:
            print(
                f"\nBest model:\n"
                f" Iteration = {self._best_model_iter}\n"
                f" {_format_score(self._best_model_score)}\n"
            )

    def _training_batches(self):
        """The buffer's mini-batches: shuffled steps, or chunks in time order with a memory."""
        if not self._policy.has_memory:
            return self._buffer.get_batches(
                self.cfg_train.num_mini_batches, self.cfg_train.num_epochs
            )
        burn_in = (
            0
            if self._memory_cfg.type == "identity"
            and not getattr(self._policy, "has_prior_expert", False)
            and getattr(self._policy, "predictor", None) is None
            else self._memory_cfg.burn_in
        )
        return self._buffer.get_sequence_batches(
            num_mini_batches=self.cfg_train.num_mini_batches,
            num_epochs=self.cfg_train.num_epochs,
            sequence_length=self._memory_cfg.sequence_length,
            burn_in=burn_in,
        )

    def _predict_chunk_actions(
        self, batch: dict[str, Any]
    ) -> tuple[th.Tensor, th.Tensor, dict[str, th.Tensor]]:
        """
        The student's actions and the action head's inputs on a mini-batch of chunks, and the
        batch of the trained (after the burn-in) steps, flattened as the memoryless mini-batches.
        """
        burn_in = batch["burn_in"]
        actions, latents = self._policy.sequence(
            batch["rgb_obs"],
            batch["robot_pose"],
            batch["episode_starts"],
            burn_in,
            return_latents=True,
            executed_actions=batch["executed_actions"],
        )
        # the latent world model's losses need the steps in time order: before the flattening
        self._world_model_losses = self._policy.world_model_losses(
            batch["executed_actions"][burn_in:],
            batch["rewards"][burn_in:],
            batch["episode_starts"][burn_in:],
        )
        if getattr(self._policy, "predictor", None) is not None:
            self._world_model_losses["clean_latent"] = self._policy.clean_latent_loss(
                batch["clean_latents"][burn_in:]
            )
        # the student's action change step to step within the chunks (not across an episode start)
        keep = (~batch["episode_starts"][burn_in:][1:]).to(actions.dtype)
        change = (actions[1:] - actions[:-1]).pow(2).sum(dim=-1)
        self._action_rate = (change * keep).sum() / keep.sum().clamp(min=1.0)
        trained = {
            key: value[burn_in:].flatten(0, 1)
            for key, value in batch.items()
            if isinstance(value, th.Tensor) and key != "episode_starts"
        }
        return actions.flatten(0, 1), latents.flatten(0, 1), trained

    def _weighted_world_model_loss(self) -> th.Tensor:
        """The world model's losses of the last chunk mini-batch, weighted (0 without the model)."""
        losses = getattr(self, "_world_model_losses", {})
        cfg = self.cfg_train.policy.multimodal.dynamics
        loss = th.tensor(0.0, device=self.device)
        if "dynamics_kl" in losses:
            loss = loss + cfg.kl_weight * losses["dynamics_kl"]
        if "reward_nll" in losses:
            loss = loss + cfg.reward_weight * losses["reward_nll"]
        if "clean_latent" in losses:
            weight = self.cfg_train.policy.latent_predictor.loss_weight
            loss = loss + weight * losses["clean_latent"]
        return loss

    def _discard_interrupted_episodes(self) -> None:
        """
        Drops the running episode statistics after the env was stepped and reset outside of the
        rollouts (by the preview), so they aren't merged with the next episodes.
        """
        for name in (
            "cur_reward_sum",
            "cur_episode_length",
            "cur_ereward_sum",  # with RND only
            "cur_ireward_sum",  # with RND only
        ):
            buffer = getattr(self.logger, name, None)
            if buffer is not None:
                buffer.zero_()

    def _update_best_model(self, it: int, score: tuple[float, float]) -> None:
        skip = self.cfg_train.best_model_skip_iters
        if it < skip or score <= self._best_model_score:
            return

        self._best_model_score = score
        self._best_model_iter = it + 1

        path = Path(self._log_dir) / "model_best.pt"
        self.save(path)
        self.logger.save_model(path=str(path), it=self._best_model_iter)

        print(
            f"New best model!\n Iteration = {self._best_model_iter}\n {_format_score(score)}"
        )

    def _compute_pose_loss(
        self, pred_poses: th.Tensor, target_poses: th.Tensor
    ) -> th.Tensor:
        """Compute pose loss with separate position and orientation components."""
        # Split into position and orientation
        pred_pos = pred_poses[:, :3]
        pred_quat = pred_poses[:, 3:7]
        target_pos = target_poses[:, :3]
        target_quat = target_poses[:, 3:7]

        # Position loss (MSE)
        pos_loss = F.mse_loss(pred_pos, target_pos)

        # Orientation loss (quaternion distance)
        # Normalize quaternions
        pred_quat = F.normalize(pred_quat, p=2, dim=1)
        target_quat = F.normalize(target_quat, p=2, dim=1)

        # Quaternion distance: 1 - |dot(q1, q2)|
        # Note: we use this as a proxy for the actual distance between two quaternions
        # because the impact of the orientation loss (auxiliary task) is not significant
        # compared to the action loss (main task)
        quat_dot = th.sum(pred_quat * target_quat, dim=1)
        quat_loss = th.mean(1.0 - th.abs(quat_dot))

        return pos_loss + quat_loss

    @property
    def _decoder_in_goal_frame(self) -> bool:
        return getattr(self._policy, "latent_pose_frame", "world") == "goal"

    def _collect_with_rl_teacher(self) -> dict[str, float]:
        """
        Collect experience from environment using stereo rgb images and object poses.
        Returns the student vs teacher statistics of the rollouts.
        """
        # Get state observation
        obs = self.env.get_observations()

        # TODO(issue#134) observation should be created only in the environment code!
        def get_obs_vis() -> th.Tensor:
            cameras = getattr(self._policy, "image_modalities", IMAGE_MODALITIES)
            obs = self.env.get_modality_observations(modalities=cameras)

            return th.cat([obs[m] for m in cameras], dim=1).float()

        sums = dict.fromkeys(
            (
                "action_error",
                "action_error_executed",
                "intervention",
                "student_norm",
                "teacher_norm",
                "teacher_saturation",
            ),
            0.0,
        )
        was_training = getattr(self._policy, "training", False)
        if hasattr(self._policy, "eval"):
            self._policy.eval()
        try:
            with th.inference_mode():
                for _ in range(self._num_steps_per_env):
                    rgb_obs = get_obs_vis()

                    teacher_action = self._teacher(obs).detach()
                    label = teacher_action
                    if self._clip_teacher_actions and self._action_squash == "clip":
                        label = teacher_action.clamp(-1.0, 1.0)

                    state = self.env.get_state_obs(self._state_obs)
                    object_pose = self.env.get_modality_observation(
                        Modality.OBJECT_POSE
                    )
                    episode_starts = _episode_starts(self.env, like=label)
                    self._buffer.add(
                        rgb_obs,
                        state,
                        object_pose,
                        label,
                        episode_starts=episode_starts,
                        # only the push_t env has a goal yaw; needed only by the decoder in the goal frame
                        goal_poses=(
                            goal_planar_pose(self.env)
                            if self._decoder_in_goal_frame
                            else None
                        ),
                        # only the push_t sim has the tee contact; needed only by the contact head
                        contacts=(
                            self.env.get_state_obs(["tee_contact"])[:, 0]
                            if getattr(self._policy, "contact_head", None) is not None
                            else None
                        ),
                        teacher_latents=(
                            th.cat(self._teacher.latent_distribution(obs), dim=-1)
                            if self._latent_distill_dim
                            else None
                        ),
                        clean_latents=self._clean_latents(state),
                    )

                    student_action = self._student_step(
                        rgb_obs.float(), state, episode_starts
                    )

                    action = student_action
                    if self._use_teacher_mixing:
                        # Simple DAgger: the teacher takes over when the student deviates too much
                        action_diff = th.norm(student_action - label, dim=-1)
                        condition = (
                            (action_diff < 1.0).unsqueeze(-1).expand_as(student_action)
                        )
                        action = th.where(condition, student_action, label)
                        sums["intervention"] += (
                            (action_diff >= 1.0).float().mean().item()
                        )
                        if isinstance(
                            getattr(self, "_memory_state", None), PriorMemoryState
                        ):
                            self._memory_state = self._memory_state._replace(
                                action=action.detach().clamp(-1.0, 1.0)
                            )
                        elif isinstance(
                            getattr(self, "_memory_state", None), PredictorState
                        ):
                            self._memory_state = self._memory_state.with_last_action(
                                action.detach().clamp(-1.0, 1.0)
                            )

                    # on the new states, unlike the action loss on the (trained on) buffer
                    sums["action_error"] += F.mse_loss(
                        student_action, teacher_action
                    ).item()
                    # what the env executes of both: comparable with and without the clipping
                    sums["action_error_executed"] += F.mse_loss(
                        self._executed(student_action),
                        self._executed(teacher_action),
                    ).item()
                    # the env squashes the actions to [-1, 1]
                    sums["student_norm"] += (
                        self._executed(student_action).norm(dim=-1).mean().item()
                    )
                    sums["teacher_norm"] += (
                        self._executed(teacher_action).norm(dim=-1).mean().item()
                    )
                    sums["teacher_saturation"] += (
                        (teacher_action.abs() > 1.0).float().mean().item()
                    )

                    next_obs, reward, done, extras = self.env.step(action)
                    # the env squashes the actions to [-1, 1]
                    self._buffer.set_last_transition(self._executed(action), reward)
                    self.logger.process_env_step(
                        rewards=reward, dones=done, extras=extras
                    )
                    obs = next_obs
        finally:
            if was_training and hasattr(self._policy, "train"):
                self._policy.train()

        n = self._num_steps_per_env
        stats = {
            "action_error_onpolicy": sums["action_error"] / n,
            "action_error_onpolicy_executed": sums["action_error_executed"] / n,
            # < 1: the student moves less than the teacher, e.g. when its prediction is averaged
            "action_norm_ratio": sums["student_norm"] / max(sums["teacher_norm"], 1e-8),
            "teacher_action_saturation": sums["teacher_saturation"] / n,
        }
        if self._use_teacher_mixing:
            stats["teacher_intervention_rate"] = sums["intervention"] / n
        return stats

    def _clean_latents(self, state: th.Tensor) -> th.Tensor | None:
        """
        The features of the images without the augmentation, the latent predictor's target: of the EMA
        student if there is one (a slowly moving target). None when nothing predicts them.
        """
        if not getattr(self, "_store_clean_latents", False):
            return None
        cameras = getattr(self._policy, "image_modalities", IMAGE_MODALITIES)
        images = innermost_env(self.env).get_modality_observations(modalities=cameras)
        rgb = th.cat([images[m] for m in cameras], dim=1).float()
        return (self._ema_policy or self._policy).clean_features(rgb, state)

    def _student_step(
        self, rgb_obs: th.Tensor, state: th.Tensor, episode_starts: th.Tensor
    ) -> th.Tensor:
        """The student's actions in the rollouts; a memory's state is carried across iterations."""
        if not self._policy.has_memory:
            return self._policy(rgb_obs, state)
        if self._memory_state is None:
            self._memory_state = self._policy.initial_memory_state(rgb_obs.shape[0])
        action, self._memory_state = self._policy.step(
            rgb_obs, state, self._memory_state, episode_starts
        )
        return action

    def _compute_recon_loss(
        self, batch: dict[str, th.Tensor]
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...] | None]:
        if not self._enable_recon:
            return th.tensor(0.0, device=self.device), None

        enc = self._policy.get_encoder()
        recons = enc.reconstruct(batch["rgb_obs"])

        recon_loss = th.tensor(0.0, device=self.device)

        for c in range(self._policy.num_cameras):
            target = batch["rgb_obs"][:, c * 3 : (c + 1) * 3]
            recon_loss += F.mse_loss(recons[c], target)

        recon_loss /= self._policy.num_cameras

        return recon_loss, recons

    def _save_reconstructions(
        self,
        batch: dict[str, th.Tensor],
        recons: tuple[th.Tensor, ...],
        it: int,
    ) -> None:
        recon_enabled = (
            self._enable_recon
            and self._save_recons
            and (it + 1) % self._save_recon_freq == 0
            and recons is not None
            and batch is not None
        )

        if not recon_enabled:
            return

        Path("reconstructions").mkdir(exist_ok=True)

        batch_idx = 0
        for c in range(self._policy.num_cameras):
            orig = batch["rgb_obs"][batch_idx, c * 3 : (c + 1) * 3].detach().cpu()
            recon = recons[c][batch_idx].detach().cpu()

            # TODO(issue#81): Save reconstructed images in ClearML
            vutils.save_image(orig, f"reconstructions/orig_iter{it + 1:04d}_c{c}.png")
            vutils.save_image(recon, f"reconstructions/recon_iter{it + 1:04d}_c{c}.png")

    def _resolve_reset_last_layer_cfg(
        self, interval: int, part: Literal["actor", "critic", "both"]
    ) -> dict:
        if interval == 0:
            return {"enabled": False, "part": "both", "interval": None}

        target = ResetLastLayerTarget.from_value(part)

        if interval is None or interval <= 0:
            return {"enabled": False, "target": target, "interval": None}

        return {"enabled": True, "target": target, "interval": interval}

    def _compute_scheduled_lr(self, it: int, total_iters: int) -> float:
        base_lr = self.cfg_train.learning_rate
        if self.cfg_train.lr_schedule != "cosine":
            return base_lr
        min_lr = self.cfg_train.min_learning_rate
        if total_iters <= 1:
            return base_lr
        progress = min(max(it / (total_iters - 1), 0.0), 1.0)
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    def _apply_lr_schedule(self, it: int, total_iters: int) -> None:
        if self.cfg_train.lr_schedule == "constant":
            return
        lr = self._compute_scheduled_lr(it=it, total_iters=total_iters)
        for group in self._optimizer.param_groups:
            group["lr"] = lr

    def _update_ema(self) -> None:
        """Updates EMA shadow weights (with warmup) and syncs BatchNorm / module buffers."""
        ema_policy = getattr(self, "_ema_policy", None)
        if ema_policy is None:
            return
        self._ema_steps += 1
        decay = min(
            self.cfg_train.ema_decay,
            (1.0 + self._ema_steps) / (10.0 + self._ema_steps),
        )
        with th.no_grad():
            for p_ema, p in zip(
                ema_policy.parameters(), self._policy.parameters(), strict=True
            ):
                p_ema.lerp_(p.detach(), 1.0 - decay)
            for b_ema, b in zip(
                ema_policy.buffers(), self._policy.buffers(), strict=True
            ):
                b_ema.copy_(b)

    def _maybe_reset_last_layer_weights(self, it: int) -> None:
        if not self._reset_last_layer_cfg["enabled"]:
            return

        interval = self._reset_last_layer_cfg["interval"]
        target = self._reset_last_layer_cfg["target"]
        if interval is None:
            return

        if (it + 1) % interval == 0:
            if not hasattr(self._policy, "reset_last_layer_weights"):
                raise AttributeError("Policy does not support reset_last_layer_weights")
            self._policy.reset_last_layer_weights(target.value)

    def _log_metrics(
        self,
        it: int,
        avg_action_loss: th.Tensor,
        avg_pose_loss: th.Tensor,
        avg_recon_loss: th.Tensor,
        current_lr: float,
        fps: float,
        forward_time: float,
        backward_time: float,
        bc_stats: dict[str, float],
        avg_latent_pose_loss: th.Tensor | None = None,
        avg_expert_pose_loss: th.Tensor | None = None,
        avg_expert_kl_loss: th.Tensor | None = None,
        avg_contact_loss: th.Tensor | None = None,
        avg_world_model_loss: th.Tensor | None = None,
        avg_action_rate_loss: th.Tensor | None = None,
        progress: TrainingProgress | None = None,
    ) -> None:
        if avg_latent_pose_loss is None:
            avg_latent_pose_loss = th.zeros_like(avg_action_loss)
        if avg_expert_pose_loss is None:
            avg_expert_pose_loss = th.zeros_like(avg_action_loss)
        if avg_contact_loss is None:
            avg_contact_loss = th.zeros_like(avg_action_loss)
        if avg_expert_kl_loss is None:
            avg_expert_kl_loss = th.zeros_like(avg_action_loss)
        if avg_world_model_loss is None:
            avg_world_model_loss = th.zeros_like(avg_action_loss)
        if avg_action_rate_loss is None:
            avg_action_rate_loss = th.zeros_like(avg_action_loss)
        total_loss = (
            avg_action_loss
            + avg_pose_loss
            + avg_recon_loss
            + avg_latent_pose_loss
            + avg_expert_pose_loss
            + avg_contact_loss
            + avg_expert_kl_loss
            + avg_world_model_loss
            + avg_action_rate_loss
        )

        self.logger.writer.add_scalar("Loss/action", avg_action_loss.item(), it)
        self.logger.writer.add_scalar("Loss/pose", avg_pose_loss.item(), it)
        self.logger.writer.add_scalar("Loss/recon", avg_recon_loss.item(), it)
        if self._policy.latent_pose_head is not None:
            self.logger.writer.add_scalar(
                "Loss/latent_pose", avg_latent_pose_loss.item(), it
            )
        if getattr(self._policy, "expert_pose_heads", None) is not None:
            self.logger.writer.add_scalar(
                "Loss/expert_pose", avg_expert_pose_loss.item(), it
            )
        if self._policy.contact_head is not None:
            self.logger.writer.add_scalar("Loss/contact", avg_contact_loss.item(), it)
        if self._policy.multimodal is not None and self._policy.multimodal.num_experts:
            self.logger.writer.add_scalar(
                "Loss/expert_kl", avg_expert_kl_loss.item(), it
            )
        if getattr(self._policy, "dynamics", None) is not None:
            self.logger.writer.add_scalar(
                "Loss/world_model", avg_world_model_loss.item(), it
            )
        if self.cfg_train.policy.action_rate_loss_weight > 0.0:
            self.logger.writer.add_scalar(
                "Loss/action_rate", avg_action_rate_loss.item(), it
            )
        self.logger.writer.add_scalar("Loss/total", total_loss.item(), it)
        self.logger.writer.add_scalar("Train/learning_rate", current_lr, it)
        self.logger.writer.add_scalar("Train/buffer_size", self._buffer.size, it)
        self.logger.writer.add_scalar("Perf/fps", fps, it)
        self.logger.writer.add_scalar("Perf/forward_time", forward_time, it)
        self.logger.writer.add_scalar("Perf/backward_time", backward_time, it)
        if self.device.type == "cuda":
            gb = 1024**3
            free, total = th.cuda.mem_get_info(self.device)
            # all processes' use of the GPU vs this process' tensors (the rest: the simulator,
            # the renderer and the allocator caches)
            self.logger.writer.add_scalar("Perf/gpu_used_gb", (total - free) / gb, it)
            self.logger.writer.add_scalar(
                "Perf/gpu_torch_peak_gb",
                th.cuda.max_memory_allocated(self.device) / gb,
                it,
            )
            self.logger.writer.add_scalar(
                "Perf/gpu_torch_reserved_gb",
                th.cuda.memory_reserved(self.device) / gb,
                it,
            )

        for name, value in bc_stats.items():
            self.logger.writer.add_scalar(f"BC/{name}", value, it)

        # The episode metrics of the envs, as in the RL training (`Episode/*`)
        episode_metrics = _mean_episode_extras(self.logger.ep_extras)
        self.logger.ep_extras.clear()
        for key, value in episode_metrics.items():
            tag = key if "/" in key else f"Episode/{key}"
            self.logger.writer.add_scalar(tag, value, it)

        mean_reward = None
        if len(self.logger.rewbuffer) > 0:
            mean_reward = statistics.mean(self.logger.rewbuffer)
            mean_length = statistics.mean(self.logger.lenbuffer)
            self.logger.writer.add_scalar("Train/mean_reward", mean_reward, it)
            self.logger.writer.add_scalar("Train/mean_episode_length", mean_length, it)

        losses = {
            "action": avg_action_loss,
            "pose": avg_pose_loss,
            "reconstruction": avg_recon_loss,
            "latent pose": avg_latent_pose_loss,
            "expert pose": avg_expert_pose_loss,
            "contact": avg_contact_loss,
            "expert KL": avg_expert_kl_loss,
            "world model": avg_world_model_loss,
            "action rate": avg_action_rate_loss,
        }
        self._print_iteration(
            it=it,
            losses={name: float(value) for name, value in losses.items()},
            current_lr=current_lr,
            fps=fps,
            forward_time=forward_time,
            backward_time=backward_time,
            bc_stats=bc_stats,
            episode_metrics=episode_metrics,
            progress=progress,
        )

    def _print_iteration(
        self,
        it: int,
        losses: dict[str, float],
        current_lr: float,
        fps: float,
        forward_time: float,
        backward_time: float,
        bc_stats: dict[str, float],
        episode_metrics: dict[str, float],
        progress: TrainingProgress | None = None,
    ) -> None:
        """
        The iteration in the console: the losses (those in use), the student in the rollouts, the timing with
        the time left. The names missing in the statistics are skipped.
        """
        training = {
            f"Loss {name}": f"{value:.6f}"
            for name, value in losses.items()
            if name == "action" or value != 0.0
        }
        training["Loss total"] = f"{sum(losses.values()):.6f}"
        training["Learning rate"] = f"{current_lr:.2e}"

        student = {}
        if len(self.logger.rewbuffer) > 0:
            student["Mean reward"] = f"{statistics.mean(self.logger.rewbuffer):.3f}"
            length = statistics.mean(self.logger.lenbuffer)
            student["Mean episode length"] = f"{length:.1f} steps"
        if "success_rate" in episode_metrics:
            success = f"{episode_metrics['success_rate']:.1%}"
            student["Success (with the teacher)"] = success
        for name, key, form in (
            ("Teacher steps", "teacher_intervention_rate", "{:.1%}"),
            ("Action error vs teacher", "action_error_onpolicy_executed", "{:.4f}"),
            ("Tee position error", "latent_pose_pos_err_cm", "{:.2f} cm"),
            ("Tee yaw error", "latent_pose_yaw_err_deg", "{:.2f} deg"),
            ("Pose head position error", "pose_pos_err_cm", "{:.2f} cm"),
        ):
            if key in bc_stats:
                student[name] = form.format(bc_stats[key])
        if getattr(self, "_best_model_iter", -1) >= 0:
            student["Best model"] = (
                f"iteration {self._best_model_iter}, "
                f"{_format_score(self._best_model_score)}"
            )

        steps = f"{int(fps)} steps/s"
        timing = {
            "Rollouts": f"{forward_time:.2f} s ({steps})",
            "Updates": f"{backward_time:.2f} s",
        }
        if self.device.type == "cuda":
            free, total = th.cuda.mem_get_info(self.device)
            gb = 1024**3
            timing["GPU memory"] = f"{(total - free) / gb:.1f}/{total / gb:.1f} GB"
        title = f"Iteration {it + 1}"
        if progress is not None:
            title = progress.header()
            timing["Iteration time"] = (
                f"{progress.iteration_time:.2f} s on average (with evaluations and previews)"
            )
            timing["Elapsed"] = format_duration(progress.elapsed)
            timing["ETA"] = (
                f"{format_duration(progress.eta)}, ends at {progress.finish_time()} "
                "(then the final evaluation)"
            )
        print(format_report(title, [training, student, timing]), flush=True)

    def save(self, path: Path, infos: dict | None = None) -> None:
        """Save model checkpoint in given `path`."""
        ema_policy = getattr(self, "_ema_policy", None)
        checkpoint = {
            "model_state_dict": (
                ema_policy.state_dict()
                if ema_policy is not None
                else self._policy.state_dict()
            ),
            "optimizer_state_dict": self._optimizer.state_dict(),
            "current_iter": self._current_iter,
            "best_model_score": list(self._best_model_score),
            "best_model_iter": self._best_model_iter,
            "config": self.cfg_train,
        }
        if ema_policy is not None:
            checkpoint["raw_model_state_dict"] = self._policy.state_dict()
            checkpoint["ema_steps"] = self._ema_steps
        th.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load(self, path: Path) -> None:
        """
        Load model checkpoint. A memoryless student's one also starts the training of the same student
        with a residual memory or a latent predictor (see `add_memory_to_checkpoint`).
        """
        checkpoint = th.load(path, map_location=self.device, weights_only=False)
        missing = {
            name.split(".")[0]
            for name in self._policy.state_dict()
            if name.startswith(_ADDED_MODULES)
            and name not in checkpoint["model_state_dict"]
        }
        if missing:
            get_logger("BCRunner").warning(
                f"No {' and '.join(sorted(missing))} in {path}: added to the student with the "
                "initial weights"
            )
            checkpoint = add_memory_to_checkpoint(checkpoint, self._policy)
        ema_policy = getattr(self, "_ema_policy", None)
        if ema_policy is not None:
            ema_policy.load_state_dict(checkpoint["model_state_dict"])
            raw_state = checkpoint.get(
                "raw_model_state_dict", checkpoint["model_state_dict"]
            )
            self._policy.load_state_dict(raw_state)
            self._ema_steps = int(checkpoint.get("ema_steps", 0))
        else:
            self._policy.load_state_dict(checkpoint["model_state_dict"])
        self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._current_iter = checkpoint["current_iter"]
        if self._current_iter == 0:
            # Checkpoints saved before the resume support always stored 0
            m = re.search(r"_(\d+)\.pt$", Path(path).name)
            if m:
                self._current_iter = int(m.group(1))
        score = checkpoint.get("best_model_score")
        if score is None:
            # the checkpoints before the preview based selection stored the mean reward only
            score = (-1.0, checkpoint.get("best_model_reward", -math.inf))
        self._best_model_score = tuple(score)
        self._best_model_iter = checkpoint.get("best_model_iter", -1)
        get_logger("BCRunner").info(
            f"Model loaded from {path} (iteration {self._current_iter})"
        )
        self._warn_on_config_mismatch(checkpoint.get("config"))

    def _warn_on_config_mismatch(self, ckpt_cfg: Any) -> None:
        """Warn if the BC config stored in the checkpoint differs from the current one."""
        logger = get_logger("BCRunner")
        if ckpt_cfg is None:
            logger.info("Checkpoint has no stored config, skipping the comparison")
            return
        try:
            ckpt_dict = (
                ckpt_cfg.as_dict() if isinstance(ckpt_cfg, BaseCfg) else ckpt_cfg
            )
            ckpt_flat = _flatten_dict(ckpt_dict)
        except (AttributeError, TypeError) as e:
            # e.g. a config pickled by an older version of `BCCfg`
            logger.warning(f"Couldn't read the checkpoint config ({e}), skipping")
            return

        current_flat = _flatten_dict(self.cfg_train.as_dict())
        diffs = [
            f"  {key}: {ckpt_flat.get(key, '<missing>')} -> "
            f"{current_flat.get(key, '<missing>')}"
            for key in sorted(ckpt_flat.keys() | current_flat.keys())
            if ckpt_flat.get(key, "<missing>") != current_flat.get(key, "<missing>")
        ]
        if diffs:
            logger.warning(
                "The current BC config differs from the checkpoint one "
                "(checkpoint -> current). The current config is used, except the "
                "optimizer state (incl. the learning rate), which is restored from "
                "the checkpoint:\n" + "\n".join(diffs)
            )

    @property
    def current_iter(self) -> int:
        return self._current_iter

    def get_inference_policy(self, device: th.device) -> Any:
        ema_policy = getattr(self, "_ema_policy", None)
        if ema_policy is not None:
            return ema_policy.to(device)
        return self._policy.to(device)

    @property
    def best_model_iter(self) -> int:
        """The `current_iter` of the best model (`model_best.pt`), -1 if none."""
        return self._best_model_iter

    def load_inference_policy(self, path: Path, device: th.device) -> Any:
        """A copy of the student with the weights of the checkpoint `path`, in the eval mode."""
        checkpoint = th.load(path, map_location=device, weights_only=False)
        clear = getattr(self._policy, "clear_transient_state", None)
        if clear is not None:
            clear()
        policy = copy.deepcopy(self._policy).to(device)
        policy.load_state_dict(checkpoint["model_state_dict"])
        return policy.eval()

    def export_policy(self, path: Path, filename: str = "policy.pt") -> None:
        raise NotImplementedError()


_IMAGE_BUFFER_DTYPES = {"float32": th.float32, "uint8": th.uint8}
# the rest of the free GPU memory is left for the training (activations, optimizer)
_BUFFER_MAX_FREE_SHARE = 0.7


def _episode_starts(env: BaseEnv, like: th.Tensor) -> th.Tensor:
    """
    [num_envs] whether the env's current step is the first of its episode (all False for an env
    without the episode counter); `like` [num_envs, ...] gives the size and device then.
    """
    episode_length = getattr(innermost_env(env), "episode_length_buf", None)
    if episode_length is None:
        return th.zeros(like.shape[0], dtype=th.bool, device=like.device)
    return episode_length == 0


def _flatten_dict(d: dict, prefix: str = "") -> dict[str, Any]:
    flat = {}
    for key, value in d.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_dict(value, name))
        else:
            flat[name] = value
    return flat


def _mean_episode_extras(ep_extras: list[dict]) -> dict[str, float]:
    """Means of the envs' `extras["episode"]` entries, e.g. the success rate of the ended episodes."""
    values: dict[str, list[float]] = {}
    for ep_info in ep_extras:
        for key, value in ep_info.items():
            if isinstance(value, th.Tensor):
                value = value.float().mean().item()
            values.setdefault(key, []).append(float(value))
    return {key: statistics.mean(v) for key, v in values.items()}


def _contact_stats(logits: th.Tensor, contacts: th.Tensor) -> dict[str, float]:
    """The contact head's accuracy, its recall of the contacts and the contacts' share."""
    predicted = logits > 0.0
    actual = contacts > 0.5
    return {
        "contact_accuracy": (predicted == actual).float().mean().item(),
        "contact_recall": (predicted & actual).sum().item()
        / max(actual.sum().item(), 1),
        "contact_rate": actual.float().mean().item(),
    }


def _pose_errors(pred_poses: th.Tensor, target_poses: th.Tensor) -> tuple[float, float]:
    """
    Mean position [m] and rotation angle [rad] errors of the [..., N, 7] (x, y, z, qw, qx, qy, qz)
    predicted poses w.r.t. the [N, 7] targets.
    """
    pos_err = th.linalg.vector_norm(pred_poses[..., :3] - target_poses[:, :3], dim=-1)
    pred_quat = F.normalize(pred_poses[..., 3:7], p=2, dim=-1)
    target_quat = F.normalize(target_poses[:, 3:7], p=2, dim=-1)
    quat_dot = th.sum(pred_quat * target_quat, dim=-1).abs().clamp(max=1.0)
    rot_err = 2 * th.acos(quat_dot)
    return pos_err.mean().item(), rot_err.mean().item()


def _format_score(score: tuple[float, float]) -> str:
    success_rate, value = score
    if success_rate < 0:
        return f"Mean reward = {value:.2f}"
    return f"Success rate = {success_rate:.3f}, mean return = {value:.2f}"
