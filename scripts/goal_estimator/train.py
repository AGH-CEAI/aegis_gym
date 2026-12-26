"""
Trains the goal estimator of the scene camera (`aegis_gym.runners.goal_estimator`), supervised with the
simulation's goals, on images of episodes driven by a BC student, and measures it over whole episodes: the
current image alone and the latch. With the env, the domain randomization and the image augmentation of
the student's task (under the ClearML agent: of this task's configuration sections).

The student only moves the arm and the tee (e.g. one trained with the true `goal_pose`). The images:
    1. short episodes (--short-episodes per env, 3 images each): many different goals;
    2. whole episodes (--long-episodes per env, every 8th image): the goal hidden by the tee and the arm.
The result is the ClearML artifact `goal_estimator`, for `eval.py --eval-goal-estimator <task id>`.

Run from the repo root:
    python -m scripts.goal_estimator.train --env push_t -a bc -B 32 -e goal_estimator --load-bc-task-id <id>
"""

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch as th

from aegis_gym.aux.logging import get_logger, setup_logger
from aegis_gym.aux.utils.clearml_models import list_clearml_checkpoint_artifacts
from aegis_gym.config import ConfigManager, ExpConfig, parse_arguments
from aegis_gym.config.types import Modality
from aegis_gym.config.types.enum_types import IMAGE_MODALITIES
from aegis_gym.envs import BaseEnv
from aegis_gym.envs.wrappers import VisionAugEnvWrapper, innermost_env
from aegis_gym.runners.bc_policy import goal_planar_pose
from aegis_gym.runners.goal_estimator import (
    GOAL_ESTIMATOR_ARCHITECTURES,
    GOAL_ESTIMATOR_ARTIFACT,
    GoalEstimator,
    GoalLatch,
    goal_errors,
    goal_estimation_loss,
    goal_target,
)
from aegis_gym.runners.policy_preview import make_visual_bc_policy
from eval import get_source_task_id, make_checkpoint_runner_loader
from train import create_env, init_clearml_task

logger = get_logger("goal_estimator")

SHORT_STEPS = (0, 10, 25)
LONG_STRIDE = 8
EVAL_STRIDE = 3
ARCHITECTURE_CHANNELS = {
    "plain": (32, 64, 128, 128),
    "residual": (48, 96, 192, 192),
}


class Rollout(NamedTuple):
    """The recorded steps [T, N, ...] of the scene camera."""

    images: th.Tensor  # uint8 [T, N, 3, H, W]
    goals: th.Tensor  # [T, N, 3], x, y [m], yaw [rad]
    starts: th.Tensor  # bool [T, N], an episode began since the last recorded step


def extra_args(p) -> None:
    p.add_argument("--short-episodes", type=int, default=600, help="per env")
    p.add_argument("--long-episodes", type=int, default=40, help="per env")
    p.add_argument(
        "--eval-rollouts", type=int, default=8, help="whole episodes per env"
    )
    p.add_argument("--train-epochs", type=int, default=40)
    p.add_argument("--train-batch-size", type=int, default=256)
    p.add_argument(
        "--architecture",
        choices=GOAL_ESTIMATOR_ARCHITECTURES,
        default="residual",
        help="of the network (residual: about half the error of plain, needs more GPU memory)",
    )
    p.add_argument(
        "--save-frames",
        type=int,
        default=20000,
        help="random training images kept as the artifact `frames` (0: none), for `finetune_real --simulated`",
    )


@th.no_grad()
def record(
    env: BaseEnv, make_policy: Callable, num_steps: int, steps: set[int]
) -> Rollout:
    """`num_steps` steps of the student from a reset, recorded at `steps` through the wrappers of `env`."""
    base = innermost_env(env)
    policy = make_policy()
    env.reset()
    images, goals, starts = [], [], []
    started = th.ones(base.num_envs, dtype=th.bool, device=base.device)
    for step in range(num_steps):
        started |= base.episode_length_buf == 0
        if step in steps:
            image = env.get_modality_observations(modalities=IMAGE_MODALITIES)[
                Modality.CAMERA_SCENE_RGB
            ]
            images.append((image.clamp(0, 1) * 255).round().to(th.uint8).cpu())
            goals.append(goal_planar_pose(base).cpu())
            starts.append(started.cpu())
            started = th.zeros_like(started)
        env.step(policy(None))
    return Rollout(th.stack(images), th.stack(goals), th.stack(starts))


def train_estimator(
    images: th.Tensor,
    goals: th.Tensor,
    epochs: int,
    batch_size: int,
    device: th.device,
    architecture: str = "plain",
) -> GoalEstimator:
    height, width = images.shape[-2:]
    estimator = GoalEstimator(
        image_resolution=(width, height),
        channels=ARCHITECTURE_CHANNELS[architecture],
        architecture=architecture,
        target_mean=goal_target(goals).mean(dim=0).tolist(),
    ).to(device)
    num_batches = len(images) // batch_size
    optimizer = th.optim.AdamW(estimator.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = th.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-3, total_steps=epochs * num_batches
    )
    targets = goal_target(goals)
    for epoch in range(epochs):
        order = th.randperm(len(images), device="cpu")
        total = 0.0
        for i in range(num_batches):
            batch = order[i * batch_size : (i + 1) * batch_size]
            mean, log_var = estimator(images[batch].to(device).float() / 255)
            loss = goal_estimation_loss(mean, log_var, targets[batch].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            th.nn.utils.clip_grad_norm_(estimator.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        logger.info(f"Epoch {epoch + 1}/{epochs}: loss {total / num_batches:.4f}")
    return estimator.eval()


@th.no_grad()
def measure(
    estimator: GoalEstimator, rollouts: list[Rollout], device: th.device
) -> dict[str, float]:
    """The errors over all the steps [mm, deg], median and 90th percentile: the image alone, the latch."""
    errors: dict[str, list[th.Tensor]] = {"image": [], "latch": []}
    for rollout in rollouts:
        latch = GoalLatch()
        for image, goal, starts in zip(*rollout, strict=True):
            target = goal_target(goal).to(device)
            mean, log_var = estimator(image.to(device).float() / 255)
            latched = latch.update(mean, log_var, starts.to(device))
            for name, estimate in (("image", mean), ("latch", latched)):
                position, yaw = goal_errors(estimate, target)
                errors[name].append(th.stack([1000 * position, th.rad2deg(yaw)], -1))
    metrics = {}
    for name, values in errors.items():
        flat = th.cat(values).cpu()
        for column, unit in enumerate(("mm", "deg")):
            metrics[f"{name}_{unit}_median"] = flat[:, column].median().item()
            metrics[f"{name}_{unit}_p90"] = flat[:, column].quantile(0.9).item()
    return metrics


def load_student(env: BaseEnv, cfg: ExpConfig, task_id: str):
    from clearml import Task

    source = Task.get_task(task_id=task_id)
    _, name = list_clearml_checkpoint_artifacts(
        source, clearml_artifact_name="checkpoint"
    )[-1]
    path = Path(source.artifacts[name].get_local_copy())
    student, iteration = make_checkpoint_runner_loader(env=env, cfg=cfg)(path)
    logger.info(f"The student {source.name}, iteration {iteration}")
    return student.eval()


def main() -> None:
    setup_logger("INFO")
    args = parse_arguments(extra_argparser=extra_args)
    opts = args.get_raw_args()
    task = init_clearml_task(
        project_name=args.project_name,
        algorithm=args.algorithm,
        control=args.control_type,
        exp_name=args.experiment_name,
    )
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    ConfigManager.setup_config(
        argv=args, device=device, task=task, source_task_id=get_source_task_id(args)
    )
    cfg = ConfigManager.get_config()
    env = create_env(cfg)
    if cfg.dr_cfg.enabled:
        env = VisionAugEnvWrapper(
            env=env, cfg_image_aug=cfg.dr_cfg.image_aug, cfg_env=cfg.env_cfg
        )
    base = innermost_env(env)
    student = load_student(env=env, cfg=cfg, task_id=args.load_bc_task_id)

    def make_policy():
        return make_visual_bc_policy(
            env=env,
            bc_policy=student,
            state_obs=cfg.bc_cfg.policy.state_obs,
            augment_images=True,
        )

    max_steps = int(base.max_episode_length)
    recorded = []
    for i in range(opts.short_episodes):
        recorded.append(
            record(env, make_policy, max(SHORT_STEPS) + 1, set(SHORT_STEPS))
        )
        if (i + 1) % 100 == 0:
            logger.info(f"Short episodes: {i + 1}/{opts.short_episodes}")
    for i in range(opts.long_episodes):
        recorded.append(
            record(env, make_policy, max_steps, set(range(0, max_steps, LONG_STRIDE)))
        )
        logger.info(f"Whole episodes: {i + 1}/{opts.long_episodes}")
    images = th.cat([r.images.flatten(0, 1) for r in recorded])
    goals = th.cat([r.goals.flatten(0, 1) for r in recorded])
    logger.info(f"Training on {len(images)} images")
    log_dir = Path(cfg.logger_cfg.local_log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if opts.save_frames > 0:
        kept = th.randperm(len(images), device="cpu")[: opts.save_frames]
        frames_path = log_dir / "goal_frames.npz"
        np.savez_compressed(
            frames_path, images=images[kept].numpy(), goals=goals[kept].numpy()
        )
        task.upload_artifact("frames", frames_path, wait_on_upload=True)
    estimator = train_estimator(
        images,
        goals,
        opts.train_epochs,
        opts.train_batch_size,
        device,
        architecture=opts.architecture,
    )

    path = log_dir / "goal_estimator.pt"
    estimator.save(path)
    task.upload_artifact(GOAL_ESTIMATOR_ARTIFACT, path)

    steps = set(range(0, max_steps, EVAL_STRIDE))
    held_out = {
        "randomized": [
            record(env, make_policy, max_steps, steps)
            for _ in range(opts.eval_rollouts)
        ]
    }
    with base.nominal_domain():
        held_out["nominal"] = [
            record(base, make_policy, max_steps, steps)
            for _ in range(opts.eval_rollouts)
        ]
    for domain, rollouts in held_out.items():
        for name, value in measure(estimator, rollouts, device).items():
            logger.info(f"{domain} {name}: {value:.2f}")
            task.get_logger().report_single_value(f"{domain}_{name}", value)
    task.flush(wait_for_uploads=True)


if __name__ == "__main__":
    main()
