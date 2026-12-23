"""Trials of a reaching policy on the real robot: the operator puts the box at each seeded target pose.

The requested pose goes over UDP to the `target_box_hologram` node of aegis_ros, which draws it on the scene
camera image. The success is computed against the requested pose, so the box must really be there.
"""

import csv
import json
import math
import socket
from collections.abc import Callable, Sequence
from pathlib import Path

import torch as th

from aegis_gym.aux.geom import transform_quat_by_quat
from aegis_gym.aux.logging import get_logger

from .policy_preview import InferencePolicy, reset_policy_memory

HOLOGRAM_ADDRESS = ("127.0.0.1", 5603)


def box_yaw(quat: th.Tensor) -> float:
    """The yaw [rad] of a downward facing target quaternion (w, x, y, z)."""
    # q = q_yaw * (0, 1, 0, 0), undone by the inverse of the half turn about x
    flip = th.tensor([[0.0, -1.0, 0.0, 0.0]], device=quat.device)
    q = transform_quat_by_quat(quat.reshape(1, 4), flip)[0]
    return 2.0 * math.atan2(q[3].item(), q[0].item())


def send_target(
    pose: th.Tensor, label: str, address: tuple[str, int] = HOLOGRAM_ADDRESS
) -> None:
    packet = {
        "x": pose[0].item(),
        "y": pose[1].item(),
        "yaw": box_yaw(pose[3:7]),
        "label": label,
    }
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(json.dumps(packet).encode(), address)


def run_target_trials(
    env,
    policy: InferencePolicy,
    seeds: Sequence[int],
    max_steps: int,
    ask: Callable[[str], str] = input,
    send: Callable[[th.Tensor, str], None] = send_target,
) -> list[dict[str, float]]:
    """
    One episode per seed. The robot goes home first and moves again only after the operator confirms
    that the box is placed ("s" skips the seed, "q" ends the trials).
    """
    logger = get_logger("TargetTrials")
    envs_idx = th.zeros(1, dtype=th.long, device=env.device)
    rows: list[dict[str, float]] = []
    for i, seed in enumerate(seeds):
        env.manipulator.ctrl_go_to_home(envs_idx)
        pose = env.get_seeded_object_pose([seed])[0]
        label = f"trial {i + 1}/{len(seeds)}, seed {seed}"
        send(pose, label)
        answer = ask(
            f"[{label}] Put the box at x {pose[0]:.3f} m, y {pose[1]:.3f} m, yaw "
            f"{math.degrees(box_yaw(pose[3:7])):.1f} deg, STEP BACK, then Enter "
            "(s: skip, q: quit): "
        )
        if answer.strip().lower() == "q":
            break
        if answer.strip().lower() == "s":
            continue
        with th.inference_mode():
            obs = env.reset_seeded(envs_idx=envs_idx, seeds=[seed])
            reset_policy_memory(policy)
            first_success = math.nan
            for step in range(max_steps):
                obs, _, _, extras = env.step(policy(obs))
                if extras["success"][0] and math.isnan(first_success):
                    first_success = (step + 1) * env.get_policy_dt()
        row = {
            "seed": seed,
            "success": float(extras["success"][0]),
            "final_pos_err_cm": 100.0 * env.tcp_pos_err[0].item(),
            "final_rot_err_deg": math.degrees(env.tcp_rot_err[0].item()),
            "first_success_s": first_success,
        }
        rows.append(row)
        logger.info(
            f"{label}: {'SUCCESS' if row['success'] else 'failure'}, "
            f"{row['final_pos_err_cm']:.1f} cm, {row['final_rot_err_deg']:.1f} deg "
            f"({int(sum(r['success'] for r in rows))}/{len(rows)} so far)"
        )
    return rows


def save_trials(rows: Sequence[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
