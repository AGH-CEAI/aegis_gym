"""Offline diagnostic: how much does the image domain randomization move the policy's readout features and actions,
compared with the distances between different states?

Runs the loaded RL policy (deterministic, clean images) through episodes; at sampled steps the same simulator state
is observed once without and ``NUM_DRAWS`` times with freshly drawn image augmentation (``dr.image_aug``; the camera
extrinsics stay nominal). For every camera readout (the pooled ``z_<camera>``), the concatenated actor latent and the
action it reports:

* ``shift``: median L2 distance clean -> augmented of the same state, and the median cosine similarity;
* ``nn_state``: median distance from a clean state to the nearest *other* clean state, ``pair_state``: median distance
  between random pairs of clean states;
* ``retrieval``: fraction of augmented vectors whose nearest clean vector is their own state (can a nearest-pattern
  clean-up, e.g. a Hopfield layer with stored clean patterns, map them back?).

The same statistics for the frozen feature maps themselves (``map_<camera>``: the map average-pooled to
``MAP_POOL`` x ``MAP_POOL`` and flattened): whether the state information survives the augmentation before any
trained readout.

Launch like ``eval.py`` (same arguments, ``--load-rl-task-id`` / ``--load-rl-model-id``); results are logged to the
ClearML task (``dr_feature_shift.json`` artifact and the console).
"""

import json

import torch as th

from aegis_gym.aux.logging import get_logger
from aegis_gym.aux.utils import resolve_checkpoint, without_clearml_load_binding
from aegis_gym.config import ConfigManager, parse_arguments
from aegis_gym.runners import OnPolicyRunner
from eval import get_source_task_id
from train import create_env, init_clearml_task

NUM_DRAWS = 4
SAMPLE_EVERY = 10
NUM_PAIRS = 20000
MAP_POOL = 7


def _stats(clean: th.Tensor, aug: th.Tensor, gen: th.Generator) -> dict[str, float]:
    """``clean`` (N, d), ``aug`` (K, N, d), on the CPU (Genesis makes CUDA the default device)."""
    with th.device("cpu"):
        return _stats_cpu(clean, aug, gen)


def _stats_cpu(clean: th.Tensor, aug: th.Tensor, gen: th.Generator) -> dict[str, float]:
    n = clean.shape[0]
    shift = (aug - clean.unsqueeze(0)).norm(dim=-1)
    cos = th.nn.functional.cosine_similarity(aug, clean.unsqueeze(0), dim=-1)
    d = th.cdist(clean, clean)
    d.fill_diagonal_(float("inf"))
    nn_state = d.min(dim=1).values
    i = th.randint(n, (NUM_PAIRS,), generator=gen)
    j = th.randint(n, (NUM_PAIRS,), generator=gen)
    keep = i != j
    pair = (clean[i[keep]] - clean[j[keep]]).norm(dim=-1)
    nearest = th.cdist(aug.reshape(-1, clean.shape[1]), clean).argmin(dim=1)
    own = th.arange(n).repeat(aug.shape[0])
    return {
        "shift_median": shift.median().item(),
        "shift_p90": shift.quantile(0.9).item(),
        "cos_median": cos.median().item(),
        "nn_state_median": nn_state.median().item(),
        "pair_state_median": pair.median().item(),
        "shift_over_nn": (shift.median() / nn_state.median()).item(),
        "shift_over_pair": (shift.median() / pair.median()).item(),
        "retrieval": (nearest == own).float().mean().item(),
    }


def main() -> None:
    logger = get_logger("DrShift")
    th.set_default_dtype(th.float32)
    args = parse_arguments()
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
    aug = env._image_augmenter
    if aug is None:
        raise RuntimeError(
            "Enable dr.enabled and dr.image_aug.enabled: there is no image augmenter."
        )

    runner = OnPolicyRunner(env=env, cfg=cfg)
    ckpt = resolve_checkpoint(
        log_dir=cfg.logger_cfg.local_log_dir,
        clearml_task_id=args.load_rl_task_id,
        clearml_model_id=args.load_rl_model_id,
        clearml_artifact_name="model",
        local_checkpoint_pattern=r"model_\d+\.pt",
    )
    with without_clearml_load_binding():
        runner.load(ckpt)
    logger.info(f"Loaded {ckpt}")
    policy = runner.get_inference_policy(device=device)
    actor = runner.runner.alg.actor
    groups = list(actor._image_groups)
    all_envs = th.arange(env.num_envs, device=device)

    def observe() -> tuple[dict[str, th.Tensor], th.Tensor, th.Tensor]:
        obs = (
            env.get_observations()
        )  # the rendered frames are cached for the state, the augmentation is not
        feats = {g: actor.readouts[g](obs[g].float()) for g in groups}
        for g in groups:
            pooled = th.nn.functional.adaptive_avg_pool2d(obs[g].float(), MAP_POOL)
            feats[f"map_{g}"] = pooled.flatten(1)
        return feats, actor.get_latent(obs), policy(obs)

    maps = [f"map_{g}" for g in groups]
    clean: dict[str, list[th.Tensor]] = {
        k: [] for k in [*maps, *groups, "latent", "action"]
    }
    augmented: dict[str, list[th.Tensor]] = {k: [] for k in clean}
    max_steps = int(cfg.env_cfg.max_steps)
    with th.inference_mode(), env.nominal_domain():
        env.reset()
        for step in range(max_steps):
            aug.clear_all()
            feats, latent, action = observe()
            if step % SAMPLE_EVERY == 0:
                for g in [*maps, *groups]:
                    clean[g].append(feats[g].float().cpu())
                clean["latent"].append(latent.float().cpu())
                clean["action"].append(action.float().cpu())
                draws = {k: [] for k in clean}
                for _ in range(NUM_DRAWS):
                    aug.resample(all_envs)
                    f2, l2, a2 = observe()
                    for g in [*maps, *groups]:
                        draws[g].append(f2[g].float().cpu())
                    draws["latent"].append(l2.float().cpu())
                    draws["action"].append(a2.float().cpu())
                aug.clear_all()
                for k, v in draws.items():
                    augmented[k].append(th.stack(v))
            env.step(action)

    gen = th.Generator(device="cpu").manual_seed(0)
    results = {}
    for k, vals in clean.items():
        c = th.cat(vals)
        a = th.cat(augmented[k], dim=1)
        results[k] = _stats(c, a, gen)
        logger.info(f"{k}: " + ", ".join(f"{m}={v:.4g}" for m, v in results[k].items()))
    results["num_states"] = th.cat(clean["action"]).shape[0]
    print(json.dumps(results, indent=1))
    task.upload_artifact("dr_feature_shift", artifact_object=results)
    for k, r in results.items():
        if isinstance(r, dict):
            for m, v in r.items():
                task.get_logger().report_single_value(f"{k}/{m}", v)


if __name__ == "__main__":
    main()
