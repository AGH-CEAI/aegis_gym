import sys
from pathlib import Path

import cv2  # noqa: F401
import torch as th
from clearml import Task

from aegis_gym.aux.logging import get_logger, setup_logger
from aegis_gym.aux.utils import (
    checkpoint_input_model,
    checkpoint_prefix,
    link_teacher_task,
    load_policy,
    resolve_checkpoint,
)
from aegis_gym.config import (
    ConfigManager,
    LaunchArgs,
    parse_arguments,
)
from aegis_gym.config.types import Algorithm, Control, ExpConfig
from aegis_gym.envs import BaseEnv, get_env_class
from aegis_gym.envs.scene import GenesisScene, RosGrcpScene
from aegis_gym.envs.wrappers import ObsPreviewEnvWrapper, VisionAugEnvWrapper
from aegis_gym.runners import BasePolicyRunner, BehaviorCloningRunner, OnPolicyRunner
from aegis_gym.runners.policy_eval import PolicyEvaluator
from aegis_gym.runners.policy_preview import (
    PolicyPreviewRecorder,
    make_visual_bc_policy,
)


def init_clearml_task(
    project_name: str | None,
    algorithm: Algorithm | None,
    control: Control | None,
    exp_name: str | None,
) -> Task:
    assert None not in (project_name, algorithm, control, exp_name)
    return Task.init(
        project_name=f"{project_name}_{algorithm!s}-{control!s}",
        task_name=f"{exp_name}_{algorithm!s}",
        auto_connect_frameworks={"pytorch": False},
        reuse_last_task_id=False,
    )


# TODO(issue#130) Real training with BC doesn't work, mark this down
def main():
    logger = get_logger("Train")

    # Set PyTorch default dtype to float32 for better performance
    th.set_default_dtype(th.float32)

    args: LaunchArgs = parse_arguments()
    # The ClearML task must exists for connecting configuration
    task = init_clearml_task(
        # TODO(issue#120) setup the ClearML task in the Configmanager to avoid the problem with project_name
        project_name=args.project_name,
        algorithm=args.algorithm,
        control=args.control_type,
        exp_name=args.experiment_name,
    )
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    source_task_id = None
    if args.algorithm == Algorithm.BC:
        # the RL teacher must match the config it was trained with
        source_task_id = ConfigManager.resolve_source_task_id(
            task_id=args.load_rl_task_id, model_id=args.load_rl_model_id
        )
        if source_task_id is not None:
            link_teacher_task(task=task, teacher_task_id=source_task_id)
    ConfigManager.setup_config(
        argv=args,
        device=device,
        task=task,
        source_task_id=source_task_id,
        source_sections=ConfigManager.SOURCE_TASK_TEACHER_SECTIONS,
    )
    cfg: ExpConfig = ConfigManager.get_config()

    env = create_env(cfg)
    logger.info("Setup done")

    if args.calibration_move or args.calibration_move_cartesian:
        logger.info("Proceeding to calibration movement")
        calibration_movment(env, cfg)
        return

    logger.info("Proceeding training")
    train_runner(env=env, cfg=cfg)
    task.flush(wait_for_uploads=True)
    logger.info(f"ClearML task: {task.get_output_log_web_page()}")


def create_policy_preview_recorder(
    env: BaseEnv, cfg: ExpConfig
) -> PolicyPreviewRecorder | None:
    """The policy preview recorder, if enabled (`enable_policy_preview`) and supported by the env."""
    if not cfg.logger_cfg.enable_policy_preview:
        return None
    if cfg.args.control_type != Control.SIM:
        get_logger("Train").info(
            "The policy preview is recorded only in the simulation."
        )
        return None
    recorder = PolicyPreviewRecorder(
        env=env, out_dir=Path(cfg.logger_cfg.local_log_dir) / "policy_preview"
    )
    if not recorder.is_available():
        get_logger("Train").warning(
            "The policy preview isn't available for this environment; skipping the recording."
        )
        return None
    return recorder


def create_policy_evaluator(
    env: BaseEnv,
    cfg: ExpConfig,
    final: bool,
    domain_randomization_seed: int | None,
    num_episodes: int | None = None,
    report_task: Task | None = None,
    out_dir: Path | None = None,
) -> PolicyEvaluator | None:
    """
    The evaluator of the student during the training (`final=False`) or of the trained models on
    the held-out seeds (`final=True`), if enabled in the logger config (or by `num_episodes`,
    which overrides its number of episodes) and supported. With `domain_randomization_seed`
    (None: the nominal domain), see `PolicyEvaluator`. The CSVs go to `out_dir` (default:
    `<local_log_dir>/policy_eval`).
    """
    logger = get_logger("Train")
    cfg_log = cfg.logger_cfg
    if final:
        num, seed_start = (
            cfg_log.policy_eval_final_episodes,
            cfg_log.policy_eval_final_seed_start,
        )
    else:
        num = cfg_log.policy_eval_episodes if cfg_log.policy_eval_interval > 0 else 0
        seed_start = cfg_log.policy_eval_seed_start
    if num_episodes is not None:
        num = num_episodes
    if num <= 0:
        return None
    if cfg.args.control_type != Control.SIM:
        logger.info("The policy evaluation runs only in the simulation.")
        return None
    if not env.supports_seeded_reset:
        logger.warning("The env has no seeded reset; skipping the policy evaluation.")
        return None
    return PolicyEvaluator(
        env=env,
        seeds=range(seed_start, seed_start + num),
        out_dir=out_dir or Path(cfg_log.local_log_dir) / "policy_eval",
        domain_randomization_seed=domain_randomization_seed,
        report_task=report_task,
    )


def evaluate_bc_student(
    evaluator: PolicyEvaluator,
    env: BaseEnv,
    student: th.nn.Module,
    cfg: ExpConfig,
    iteration: int,
    **evaluate_kwargs,
) -> dict[str, float]:
    """Evaluates the BC `student` (in the eval mode, its training mode is restored afterwards)."""
    was_training = student.training
    student.eval()
    metrics = evaluator.evaluate(
        policy=make_visual_bc_policy(
            env=env,
            bc_policy=student,
            state_obs=cfg.bc_cfg.policy.state_obs,
            augment_images=evaluator.randomizes_domain,
        ),
        iteration=iteration,
        **evaluate_kwargs,
    )
    student.train(was_training)
    return metrics


FINAL_EVAL_TITLE = "policy_eval_final"
# `eval.py --evaluate-checkpoints` without `--eval-episodes` while the config's final one is off
DEFAULT_FINAL_EVAL_EPISODES = 1000


def evaluate_final_bc_models(
    evaluator: PolicyEvaluator,
    env: BaseEnv,
    runner: BehaviorCloningRunner,
    cfg: ExpConfig,
    best_model_path: Path | None,
) -> None:
    """
    The last and the best (`best_model_path`, if another one) model on the held-out seeds,
    reported as `policy_eval_final_last` / `_best` (also as the task's single values).
    """
    logger = get_logger("Train")
    device = cfg.get_device()
    last_iter, best_iter = runner.current_iter, runner.best_model_iter
    best_is_last = best_iter in (-1, last_iter)
    if not best_is_last and best_model_path is None:
        logger.warning(
            f"The best model {best_iter} isn't in the local log dir; evaluating the last one only."
        )
    suffix = evaluator.title_suffix
    titles = [f"{FINAL_EVAL_TITLE}_last{suffix}"]
    if best_is_last:
        titles.append(f"{FINAL_EVAL_TITLE}_best{suffix}")
    logger.info(
        f">>> (BC) Final evaluation of the model {last_iter} on {evaluator.num_episodes} episodes"
    )
    evaluate_bc_student(
        evaluator=evaluator,
        env=env,
        student=runner.get_inference_policy(device=device),
        cfg=cfg,
        iteration=last_iter,
        titles=titles,
        single_values=True,
    )
    if best_is_last or best_model_path is None:
        return
    logger.info(f">>> (BC) Final evaluation of the best model {best_iter}")
    evaluate_bc_student(
        evaluator=evaluator,
        env=env,
        student=runner.load_inference_policy(path=best_model_path, device=device),
        cfg=cfg,
        iteration=best_iter,
        titles=[f"{FINAL_EVAL_TITLE}_best{suffix}"],
        single_values=True,
    )


def create_env(cfg: ExpConfig) -> BaseEnv:
    logger = get_logger("Train")
    args: LaunchArgs = cfg.args
    control_type = args.control_type

    scene = None
    if control_type == Control.SIM:
        # the `sim-genesis` extra: importing train/eval needs no simulator (e.g. the tests)
        import genesis as gs

        gs.init(logging_level="info", precision="32", seed=cfg.rl_cfg.seed)
        scene = GenesisScene(cfg=cfg, device=cfg.get_device())
    if control_type == Control.ROS:
        if RosGrcpScene is None:
            logger.error("Can not import RosGrcpScene. Exiting")
            sys.exit()
        scene = RosGrcpScene(cfg=cfg, device=cfg.get_device())

    if scene is None:
        raise ValueError("Scene is None")

    env_cls = get_env_class(cfg.env_cfg.env_name)
    return env_cls(scene=scene, cfg=cfg)


def calibration_movment(env: BaseEnv, cfg: ExpConfig) -> None:
    logger = get_logger("Train")
    args = cfg.args
    device = cfg.get_device()

    cart_diff = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    joints_diff = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    steps = args.calibration_steps

    if args.calibration_movment:
        n_j = len(args.calibration_move)
        joints_diff[:n_j] = args.calibration_move
        logger.info(f">>> Starting relative joints movement of {joints_diff}")
        joints_diff = th.tensor(joints_diff, device=device)
        joints_diff[:6] *= th.pi / 180.0
        joints_diff.unsqueeze(dim=0)
        # TODO(issue#128) introduce a calibration feature for the BaseEnv
        env.calib_run(joints_diff=joints_diff, steps=steps)

    if args.calibration_move_cartesian:
        n_j = len(args.calibration_move_cartesian)
        cart_diff[:n_j] = args.calibration_move_cart
        logger.info(f">>> Starting relative cartesian movement of {cart_diff}")
        cart_diff = th.tensor([cart_diff], device=device)
        cart_diff.unsqueeze(dim=0)
        # TODO(issue#128) introduce a calibration feature for the BaseEnv
        env.calib_run(cart_diff=cart_diff, steps=steps)

    logger.info(">>> Finished relative joints movement.")


def train_runner(env: BaseEnv, cfg: ExpConfig) -> None:
    logger = get_logger("Train")
    args = cfg.args

    # TODO(issue#120) consider saving the whole config before starting training
    match args.algorithm:
        case Algorithm.BC:
            logger.info(">>> Starting training: Behavioral Cloning (BC)")

            logger.info(">>> (BC) Loading RL policy")
            teacher_policy = load_policy(
                env=env, cfg=cfg, alg=Algorithm.RL, input_model_name="rl_teacher"
            )

            if cfg.dr_cfg.enabled:
                logger.info(">>> (BC) Wrapping env with VisionAugWrapper")
                env = VisionAugEnvWrapper(
                    env=env, cfg_image_aug=cfg.dr_cfg.image_aug, cfg_env=cfg.env_cfg
                )

            if cfg.debug_cfg.enabled and (
                cfg.debug_cfg.enable_vis_preview or cfg.debug_cfg.enable_record_obs
            ):
                logger.info(">>> (BC) Wrapping env with ObsPreviewEnvWrapper")
                env = ObsPreviewEnvWrapper(env=env, cfg_debug=cfg.debug_cfg)

            logger.info(">>> (BC) Preparing policy runner")
            runner = BehaviorCloningRunner(
                env=env,
                cfg=cfg,
                teacher=teacher_policy,
            )
            if args.resume:
                resume_runner(
                    runner=runner,
                    cfg=cfg,
                    algorithm=Algorithm.BC,
                    task_id=args.load_bc_task_id,
                    model_id=args.load_bc_model_id,
                    local_checkpoint_pattern=r"checkpoint_\d+\.pt",
                )
            preview = create_policy_preview_recorder(env=env, cfg=cfg)

            def record_preview(iteration: int) -> dict[str, float]:
                student = runner.get_inference_policy(device=cfg.get_device()).eval()
                metrics = preview.record(
                    policy=make_visual_bc_policy(
                        env=env,
                        bc_policy=student,
                        state_obs=cfg.bc_cfg.policy.state_obs,
                    ),
                    iteration=iteration,
                )
                # the same module keeps training (its BatchNorm and Dropout layers)
                student.train()
                return metrics

            evaluator = create_policy_evaluator(
                env=env,
                cfg=cfg,
                final=False,
                domain_randomization_seed=cfg.logger_cfg.policy_eval_dr_seed,
            )

            def run_evaluation(iteration: int) -> dict[str, float]:
                return evaluate_bc_student(
                    evaluator=evaluator,
                    env=env,
                    student=runner.get_inference_policy(device=cfg.get_device()),
                    cfg=cfg,
                    iteration=iteration,
                    titles=[f"policy_eval{evaluator.title_suffix}"],
                )

            logger.info(">>> (BC) Starting runner")
            runner.learn(
                num_learning_iterations=args.max_iterations,
                preview=record_preview if preview is not None else None,
                preview_interval=cfg.logger_cfg.policy_preview_interval,
                evaluate=run_evaluation if evaluator is not None else None,
                eval_interval=cfg.logger_cfg.policy_eval_interval,
            )

            if preview is not None:
                logger.info(">>> (BC) Recording the final policy preview")
                record_preview(iteration=max(runner.current_iter - 1, 0))

            final_evaluator = create_policy_evaluator(
                env=env,
                cfg=cfg,
                final=True,
                domain_randomization_seed=cfg.logger_cfg.policy_eval_dr_seed,
            )
            if final_evaluator is not None:
                best_path = Path(cfg.logger_cfg.local_log_dir) / "model_best.pt"
                evaluate_final_bc_models(
                    evaluator=final_evaluator,
                    env=env,
                    runner=runner,
                    cfg=cfg,
                    best_model_path=best_path if best_path.exists() else None,
                )

        case Algorithm.RL:
            logger.info(">>> Starting training: Reinforcement Learning (RL)")

            if cfg.debug_cfg.enabled and (
                cfg.debug_cfg.enable_vis_preview or cfg.debug_cfg.enable_record_obs
            ):
                logger.info(">>> (RL) Wrapping env with ObsPreviewEnvWrapper")
                env = ObsPreviewEnvWrapper(env=env, cfg_debug=cfg.debug_cfg)

            logger.info(">>> (RL) Preparing policy runner")
            runner = OnPolicyRunner(env=env, cfg=cfg)
            if args.resume:
                resume_runner(
                    runner=runner,
                    cfg=cfg,
                    algorithm=Algorithm.RL,
                    task_id=args.load_rl_task_id,
                    model_id=args.load_rl_model_id,
                    local_checkpoint_pattern=r"model_\d+\.pt",
                )
            preview = create_policy_preview_recorder(env=env, cfg=cfg)
            preview_interval = cfg.logger_cfg.policy_preview_interval

            logger.info(">>> (RL) Starting runner")
            if preview is not None and preview_interval > 0:

                def record_preview(iteration: int) -> None:
                    policy = runner.get_inference_policy(device=cfg.get_device())
                    preview.record(policy=policy, iteration=iteration)

                runner.learn_in_chunks(
                    num_learning_iterations=cfg.rl_cfg.max_iterations,
                    chunk_iterations=preview_interval,
                    on_chunk_end=record_preview,
                    # re-desynchronize the episodes after every preview reset
                    init_at_random_ep_len=True,
                )
            else:
                runner.learn(
                    num_learning_iterations=cfg.rl_cfg.max_iterations,
                    init_at_random_ep_len=True,
                )
            if preview is not None:
                logger.info(">>> (RL) Recording the final policy preview")
                preview.record(
                    policy=runner.get_inference_policy(device=cfg.get_device()),
                    iteration=runner.current_iter,
                )
            # TODO(issue#120) debug why RL model in CleaRML gets model configuration as BC config
    logger.info("Training finished.")


def resume_runner(
    runner: BasePolicyRunner,
    cfg: ExpConfig,
    algorithm: Algorithm,
    task_id: str | None,
    model_id: str | None,
    local_checkpoint_pattern: str,
) -> None:
    """Restore the runner from a checkpoint and mark the ClearML task as resumed."""
    logger = get_logger("Train")
    alg_name = str(algorithm).upper()
    try:
        ckpt = resolve_checkpoint(
            log_dir=cfg.logger_cfg.local_log_dir,
            clearml_task_id=task_id,
            clearml_model_id=model_id,
            clearml_artifact_name=checkpoint_prefix(algorithm),
            local_checkpoint_pattern=local_checkpoint_pattern,
        )
    except FileNotFoundError as e:
        if task_id is not None or model_id is not None:
            raise
        alg = str(algorithm)
        raise FileNotFoundError(
            f"{e}\nCannot resume locally from {cfg.logger_cfg.local_log_dir}. "
            "The default local log dir lives in `/tmp`, which is cleared when the "
            "`aegis_gym_run` container exits and usually on a host reboot. "
            f"Resume from ClearML with `--load-{alg}-task-id` or "
            f"`--load-{alg}-model-id` instead, or set a persistent `local_log_dir`."
        ) from e
    logger.info(f">>> ({alg_name}) Resuming training from checkpoint: {ckpt}")
    with checkpoint_input_model(
        name=f"{algorithm!s}_resumed_checkpoint",
        clearml_task_id=task_id,
        clearml_model_id=model_id,
        clearml_artifact_name=checkpoint_prefix(algorithm),
    ):
        runner.load(ckpt)
    # the loaded optimizer state carries the checkpoint's learning rate (and `OnPolicyRunner.load()` copies it into
    # `alg.learning_rate`): with the fixed schedule it would never change, so the configured
    # `algorithm.learning_rate` (e.g. a smaller one for fine-tuning) takes effect here
    alg = getattr(getattr(runner, "runner", runner), "alg", None)
    lr = (
        (cfg.rl_cfg.as_dict().get("algorithm") or {}).get("learning_rate")
        if algorithm == Algorithm.RL
        else None
    )
    if alg is not None and lr is not None and hasattr(alg, "optimizer"):
        alg.learning_rate = lr
        for group in alg.optimizer.param_groups:
            group["lr"] = lr
        logger.info(f">>> ({alg_name}) Learning rate after resume: {lr}")
    mark_task_as_resumed(
        algorithm=algorithm,
        ckpt=ckpt,
        start_iteration=runner.current_iter,
        task_id=task_id,
        model_id=model_id,
    )


def mark_task_as_resumed(
    algorithm: Algorithm,
    ckpt: Path,
    start_iteration: int,
    task_id: str | None,
    model_id: str | None,
) -> None:
    """Note the resume source in the ClearML task description (INFO tab) and tags,
    and link the source task as the parent (lineage in the ClearML UI)."""
    task = Task.current_task()
    if task is None:
        return

    parent_task_id = ConfigManager.resolve_source_task_id(
        task_id=task_id, model_id=model_id
    )
    if parent_task_id is not None:
        task.set_parent(parent_task_id)

    if model_id is not None:
        source = f"ClearML model ID: {model_id}"
        source_tag = f"resumed_from:model/{model_id}"
    elif task_id is not None:
        source = f"ClearML task ID: {task_id}"
        source_tag = f"resumed_from:task/{task_id}"
    else:
        source = "local log dir"
        source_tag = "resumed_from:local"
    note = (
        f"Resumed {str(algorithm).upper()} training from {source}\n"
        f"Checkpoint: {ckpt.name}\n"
        f"Starting iteration: {start_iteration}"
    )

    comment = task.comment or ""
    task.set_comment(f"{comment}\n\n{note}" if comment else note)
    task.add_tags(["resumed", source_tag])


if __name__ == "__main__":
    setup_logger("INFO")
    logger = get_logger("Train")

    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n\n\nExiting (invoked by user)")
