"""
Fine-tunes a goal estimator on the scene camera's frames recorded on the robot (the `images` of the
`ep_<N>.npz` files, [T, 9, 64, 64] uint8, the scene camera first), with the red marker moved to random goals
(`GoalMarkerPaste`). No labels are needed. The marker at one known place would teach the network a constant.
Runs on the CPU in a few minutes (the residual network: on a GPU, `--device cuda`). With `--simulated` (the artifact `frames` of the estimator's training task) half
of every batch is simulated, so the simulation's randomized appearances aren't forgotten.

The `--held-out` recordings aren't trained on: they are left as recorded, with the marker where it lay
(`--marker`), and the error of the latched goal is reported before and after.

Run from the repo root:
    python -m scripts.goal_estimator.finetune_real --estimator goal_estimator.pt --out tuned.pt \
        --recordings 'sim2real_2026-12-10/*' --held-out 'sim2real_2026-12-15/*' --marker 0.457 -0.040 0
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch as th

from aegis_gym.aux.logging import get_logger, setup_logger
from aegis_gym.config.types import SceneCameraCfg
from aegis_gym.runners.goal_estimator import (
    GoalEstimator,
    GoalLatch,
    goal_errors,
    goal_estimation_loss,
    goal_target,
)
from aegis_gym.runners.goal_marker_paste import GoalMarkerPaste

logger = get_logger("goal_finetune")

# the calibrated scene camera and the table (`config/defaults/env.yaml`)
SCENE_CAMERA = SceneCameraCfg(
    pos=[0.3293, -0.0079, 1.1546],
    quat=[-0.00797, 0.70893, 0.70522, -0.00383],
    fov=37.68,
)
TABLE_Z = -0.003
FIRST_TABLE_ROW_SHARE = 34 / 64  # below the table's edge
# the goals of the simulation's training (`goal_randomization` of the push_t presets)
GOAL_X, GOAL_Y = (0.42, 0.52), (-0.1, 0.1)
FALLBACK_COLOR = np.array([190.0, 40.0, 40.0])
# a recording without a frame with this much of the marker is left out of the held-out errors
MIN_RED_PIXELS, MIN_REDNESS = 10, 70


def find_recordings(patterns: list[str]) -> list[Path]:
    return sorted(
        path
        for pattern in patterns
        for folder in Path().glob(pattern)
        for path in folder.glob("ep_*.npz")
    )


def load_scene_frames(path: Path) -> np.ndarray:
    """[T, H, W, 3] uint8 RGB of the scene camera."""
    with np.load(path, allow_pickle=True) as episode:
        return episode["images"][:, :3].transpose(0, 2, 3, 1)


def moved_marker_images(
    paths: list[Path], stride: int, goals_per_frame: int, rng: np.random.Generator
) -> tuple[th.Tensor, th.Tensor]:
    """The images [N, 3, H, W] uint8 with the marker at random goals [N, 3]."""
    images, goals = [], []
    paste = None
    for path in paths:
        frames = load_scene_frames(path)
        if paste is None:
            size = frames.shape[1]
            paste = GoalMarkerPaste(
                camera=SCENE_CAMERA,
                image_size=size,
                table_z=TABLE_Z,
                first_table_row=round(FIRST_TABLE_ROW_SHARE * size),
            )
        color = paste.marker_color(frames[::25])
        color = FALLBACK_COLOR if color is None else color
        for frame in frames[::stride]:
            for _ in range(goals_per_frame):
                goal = (
                    rng.uniform(*GOAL_X),
                    rng.uniform(*GOAL_Y),
                    rng.uniform(-math.pi, math.pi),
                )
                images.append(paste.move(frame, goal, color))
                goals.append(goal)
    stacked = th.as_tensor(np.stack(images)).permute(0, 3, 1, 2)
    return stacked, th.tensor(goals, dtype=th.float32)


def photometric_jitter(images: th.Tensor) -> th.Tensor:
    n = len(images)

    def signed(scale: float, *shape: int) -> th.Tensor:
        return scale * (2 * th.rand(n, *shape) - 1)

    images = images * (1 + signed(0.5, 1, 1, 1)) * (1 + signed(0.08, 3, 1, 1))
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    images = (images - mean) * (1 + signed(0.4, 1, 1, 1)) + mean
    return (images + 0.02 * th.randn_like(images)).clamp(0, 1)


def finetune(
    estimator: GoalEstimator,
    images: th.Tensor,
    goals: th.Tensor,
    epochs: int,
    batch_size: int,
    simulated: tuple[th.Tensor, th.Tensor] | None = None,
) -> None:
    """`simulated`: images and goals making half of every batch, already augmented by the simulation."""
    device = next(estimator.parameters()).device
    targets = goal_target(goals)
    if simulated is not None:
        batch_size //= 2
        simulated_images, simulated_targets = simulated[0], goal_target(simulated[1])
    num_batches = len(images) // batch_size
    optimizer = th.optim.AdamW(estimator.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = th.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=5e-4, total_steps=epochs * num_batches
    )
    estimator.train()
    for epoch in range(epochs):
        order = th.randperm(len(images))
        total = 0.0
        for i in range(num_batches):
            batch = order[i * batch_size : (i + 1) * batch_size]
            inputs = photometric_jitter(images[batch].float() / 255)
            target = targets[batch]
            if simulated is not None:
                extra = th.randint(len(simulated_images), (batch_size,))
                inputs = th.cat([inputs, simulated_images[extra].float() / 255])
                target = th.cat([target, simulated_targets[extra]])
            mean, log_var = estimator(inputs.to(device))
            loss = goal_estimation_loss(mean, log_var, target.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            th.nn.utils.clip_grad_norm_(estimator.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        logger.info(f"Epoch {epoch + 1}/{epochs}: loss {total / num_batches:.4f}")
    estimator.eval()


@th.no_grad()
def latched_errors(
    estimator: GoalEstimator, paths: list[Path], marker: list[float]
) -> tuple[th.Tensor, th.Tensor]:
    """The errors [mm], [deg] of the goal latched over each recording, those with the marker never seen left out."""
    device = next(estimator.parameters()).device
    target = goal_target(th.tensor([[*marker[:2], math.radians(marker[2])]]))
    millimetres, degrees = [], []
    for path in paths:
        frames = load_scene_frames(path)
        pixels = frames.astype(np.int32)
        red = pixels[..., 0] - np.maximum(pixels[..., 1], pixels[..., 2]) > MIN_REDNESS
        if red.sum(axis=(1, 2)).max() < MIN_RED_PIXELS:
            continue
        latch, never = GoalLatch(), th.tensor([False])
        for frame in th.as_tensor(frames).permute(0, 3, 1, 2):
            estimate = estimator(frame[None].to(device).float() / 255)
            goal = latch.update(*(x.cpu() for x in estimate), never)
        position, yaw = goal_errors(goal, target)
        millimetres.append(1000 * position)
        degrees.append(th.rad2deg(yaw))
    return th.cat(millimetres), th.cat(degrees)


def main() -> None:
    setup_logger("INFO")
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--estimator", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recordings", nargs="+", required=True, help="folders (globs)")
    p.add_argument("--held-out", nargs="*", default=[], help="folders (globs)")
    p.add_argument("--marker", nargs=3, type=float, help="x y [m] yaw [deg]")
    p.add_argument("--simulated", type=Path, help="npz with `images` and `goals`")
    p.add_argument("--stride", type=int, default=12)
    p.add_argument("--goals-per-frame", type=int, default=3)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="the residual network needs a GPU")
    opts = p.parse_args()
    if opts.held_out and opts.marker is None:
        p.error("--held-out needs the --marker's place")

    held_out = find_recordings(opts.held_out)
    paths = [x for x in find_recordings(opts.recordings) if x not in held_out]
    if not paths:
        raise FileNotFoundError(f"No ep_*.npz in {opts.recordings}")
    th.manual_seed(opts.seed)
    estimator = GoalEstimator.load(opts.estimator, device=opts.device)

    def report(when: str) -> None:
        if not held_out:
            return
        mm, deg = latched_errors(estimator, held_out, opts.marker)
        logger.info(
            f"{when}: {len(mm)} held-out episodes, latched goal error median {mm.median():.1f} mm "
            f"{deg.median():.1f} deg, max {mm.max():.1f} mm {deg.max():.1f} deg"
        )

    report("Before")
    images, goals = moved_marker_images(
        paths, opts.stride, opts.goals_per_frame, np.random.default_rng(opts.seed)
    )
    logger.info(f"{len(images)} images from {len(paths)} recordings")
    simulated = None
    if opts.simulated:
        with np.load(opts.simulated) as data:
            simulated = (th.as_tensor(data["images"]), th.as_tensor(data["goals"]))
    finetune(estimator, images, goals, opts.epochs, opts.batch_size, simulated)
    report("After")
    estimator.save(opts.out)
    logger.info(f"Saved {opts.out}")


if __name__ == "__main__":
    main()
