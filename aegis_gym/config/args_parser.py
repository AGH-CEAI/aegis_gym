import ast
import sys
import time
from argparse import ArgumentParser, ArgumentTypeError, BooleanOptionalAction
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aegis_gym.aux.logging import get_logger

from .types import Algorithm, Control


@dataclass(slots=True, frozen=True)
class LaunchArgs:
    config_path: Path | None

    experiment_name: str | None
    disable_headless: bool | None
    num_envs: int | None
    episode_length_s: float | None
    project_name: str | None

    enable_plotjuggler: bool | None
    max_iterations: int | None
    algorithm: Algorithm | None

    # TODO(issue#111) think how to generalize it (multiple models for an experiments)
    # IDEA: connect model_id to somekind of architecture info/store architecture config in the model.
    # IDEA: move rl/bc model passing to a configuration file:
    load_rl_task_id: str | None
    load_rl_model_id: str | None
    load_bc_task_id: str | None
    load_bc_model_id: str | None
    resume: bool | None

    enforce_current_config: bool | None
    control_type: Control | None
    env_name: str | None
    env_specific_dict: dict | None
    ignore_env_dict_validation: bool | None

    calibration_move: list | None
    calibration_move_cartesian: list | None
    calibration_steps: int | None

    visualize_camera: bool | None
    disable_cameras: bool | None

    debug_enable: bool | None
    debug_preview_vis_obs: bool | None
    debug_record_vis_obs: bool | None
    debug_record_dir: Path | None

    enable_recording: bool | None
    video_path: Path | None
    load_from_pickle: bool | None
    bc_all_checkpoints: bool | None
    bc_eval_every: int | None
    preview_checkpoints: bool | None
    seed: int | None
    _args_raw: Any
    evaluate_checkpoints: bool | None = None
    eval_episodes: int | None = None
    eval_dr_seed: int | None = None
    eval_camera_blackout: str | None = None
    eval_blackout_fill: str | None = None
    eval_blackout_segment: str | None = None
    eval_tag: str | None = None
    eval_tee_color: str | None = None
    eval_goal_estimator: str | None = None

    def get_raw_args(self) -> Any:
        return self._args_raw

    def as_dict(self) -> dict:
        return {slot: getattr(self, slot) for slot in self.__slots__}


def parse_arguments(
    argv: list[str] | None = None, extra_argparser: Callable | None = None
) -> LaunchArgs:
    from ..envs import available_envs

    def str_to_list(arg: str | None) -> list[float] | None:
        if arg is None:
            return None
        return ast.literal_eval(arg)

    def str_to_dict(arg: str | None) -> dict | None:
        if arg is None:
            return None
        try:
            value = ast.literal_eval(arg)
        except (SyntaxError, ValueError) as err:
            raise ArgumentTypeError(f"Not a valid dict literal: {arg}") from err
        if not isinstance(value, dict):
            raise ArgumentTypeError(f"Expected a dict, got: {type(value).__name__}")
        return value

    if argv is None:
        argv = sys.argv

    p = ArgumentParser(
        prog="DeepRL Experiment Runner",
        description="Run a parametrized training or evaluation of a RL model.",
        add_help=True,
    )

    p.add_argument("-c", "--config", type=Path, default=None)

    p.add_argument("-e", "--exp-name", type=str, default=None)
    p.add_argument(
        "-v",
        "--vis",
        action="store_true",
        default=None,
        help="Enable Genesis visual preview",
    )
    p.add_argument("-B", "--num-envs", type=int, default=None)
    p.add_argument("--episode-length-s", type=float, default=None)
    p.add_argument(
        "--project-name", type=str, default="TEST_PLAYGROUND/aegis_grasp"
    )  # TODO(issue#111) take it from the file if none is given
    p.add_argument(
        "--plotjuggler",
        action="store_true",
        default=False,
        help="Enable UDP server for PlotJuggler",
    )
    p.add_argument("--max-iterations", type=int, default=None)
    p.add_argument(
        "-a",
        "--algorithm",
        type=Algorithm,
        choices=list(Algorithm),
        default=Algorithm.RL,
    )
    p.add_argument("--load-rl-task-id", type=str, default=None)
    p.add_argument("--load-rl-model-id", type=str, default=None)
    p.add_argument("--load-bc-task-id", type=str, default=None)
    p.add_argument("--load-bc-model-id", type=str, default=None)
    p.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help=(
            "Continue the training from a checkpoint: the model, optimizer state and "
            "iteration counter are restored. RL: the checkpoint is taken from "
            "`--load-rl-model-id`, `--load-rl-task-id` or, if neither is given, "
            "the latest `model_<N>.pt` in the local log dir of the experiment. "
            "BC: the same with `--load-bc-model-id`, `--load-bc-task-id` or the latest "
            "`checkpoint_<N>.pt` (the RL teacher is still set by `--load-rl-*`). "
            "NOTE: the local log dir defaults to `/tmp/aegis_gym_logs_<user>/`, which "
            "doesn't survive a container exit (`aegis_gym_run`) or a host reboot; "
            "prefer the ClearML IDs for a durable resume."
        ),
    )
    p.add_argument(
        "--enforce-current-config",
        action="store_true",
        help="Do not load config from RL/BC checkpoint",
    )
    # changed --stage to --control
    p.add_argument(
        "--control", type=Control, choices=list(Control), default=Control.SIM
    )
    p.add_argument(
        "--env",
        type=str,
        choices=available_envs(),
        default=None,
        help="Environment selection via short name",
    )
    p.add_argument(
        "--env-dict",
        type=str_to_dict,
        default=None,
        help=(
            "Override entries of the environment's `env_specific_dict` with a dict "
            'literal, e.g. \'{"friction": 0.9, "reward_scales": {"keypoints": 2.0}}\'. '
            "The entries that are not given keep their default value."
        ),
    )
    p.add_argument(
        "--ignore-env-dict-validation",
        action="store_true",
        default=False,
        help=(
            "Do not validate the `env_specific_dict` entries against the defaults "
            "of the selected environment. Unknown keys are then passed through."
        ),
    )
    p.add_argument("--calibration-move", type=str_to_list, default=None)
    p.add_argument("--calibration-move-cart", type=str_to_list, default=None)
    p.add_argument("--calibration-steps", type=int, default=None)
    p.add_argument("--visualize-camera", action="store_true", default=False)
    p.add_argument("--disable-cameras", action="store_true", default=False)

    p.add_argument(
        "--debug-enable",
        action="store_true",
        default=False,
        help="Enable debugging tools",
    )
    p.add_argument(
        "--debug-vis-preview",
        action="store_true",
        default=False,
        help="Show a windows with preview of the visual observations.",
    )
    p.add_argument(
        "--debug-record-vis-obs",
        action="store_true",
        default=False,
        help="Record visual observations to a given directory in '--debug-record-dir'.",
    )
    p.add_argument("--debug-record-dir", type=Path, default=Path("/tmp/aegis_vis_obs"))

    p.add_argument(
        "--record",
        action=BooleanOptionalAction,
        default=None,
        help=(
            "Record the policy preview video on the fixed POLICY_PREVIEW_SEEDS and report it "
            "to the ClearML Debug Samples (simulation only; at the end of the training, or of "
            "the evaluation). Overrides `enable_policy_preview` from the logger config "
            "(disabled by default)."
        ),
    )
    p.add_argument(
        "--video-path",
        type=Path,
        default=None,
        help="Path to save the video file (default: auto-generated)",
    )
    p.add_argument(
        "--load-from-pickle",
        action="store_true",
        help="Load configs from saved pickle instead of generating them from code",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for box poses across checkpoints",
    )

    p.add_argument(
        "--bc-all-checkpoints",
        action="store_true",
        default=False,
        help="Sweep over all BC training checkpoints",
    )
    p.add_argument(
        "--bc-eval-every",
        type=int,
        default=None,
        help="Sweep every N-th BC checkpoint",
    )
    p.add_argument(
        "--preview-checkpoints",
        action="store_true",
        default=False,
        help=(
            "Evaluation only: record the policy preview of every `model_<N>` checkpoint of the "
            "ClearML training task (`--load-rl-task-id`, or `--load-bc-task-id` with `-a bc`) and "
            "report it to that task's Debug Samples at the checkpoint's training iteration, e.g. "
            "for a training run without the preview. The task must not be published."
        ),
    )

    p.add_argument(
        "--evaluate-checkpoints",
        action="store_true",
        default=False,
        help=(
            "Evaluation only: the success rate of the best (`model_best`) and the last checkpoint "
            "of the ClearML training task (`--load-rl-task-id`, or `--load-bc-task-id` with "
            "`-a bc`) on the held-out seeds (`logger.policy_eval_final_*`), reported to that task "
            "as `policy_eval_final_best` / `_last`. The task must not be published."
        ),
    )
    p.add_argument(
        "--eval-episodes",
        type=int,
        default=None,
        help=(
            "With `--evaluate-checkpoints`: the number of episodes (default: the config's "
            "`policy_eval_final_episodes`, 1000 if it's off)."
        ),
    )
    p.add_argument(
        "--eval-dr-seed",
        type=int,
        default=None,
        help=(
            "With `--evaluate-checkpoints`: evaluate with the configured domain randomization "
            "drawn from this seed (default: the nominal domain)."
        ),
    )

    p.add_argument(
        "--eval-camera-blackout",
        default=None,
        help=(
            "With `--evaluate-checkpoints`: this camera (e.g. `cam_scene`) replaced in every episode "
            "(`--eval-blackout-fill`), the policy not told; reported as `..._blackout_<camera>` with "
            "the gPoE gate weights (`gate_weight_<modality>`). The nominal domain only."
        ),
    )
    p.add_argument(
        "--eval-blackout-fill",
        default=None,
        help="With `--eval-camera-blackout`: black, color (a solid colour per episode; default), noise, exposure or mixed.",
    )
    p.add_argument(
        "--eval-blackout-segment",
        default=None,
        help=(
            "With `--eval-camera-blackout`: a transient blackout instead of the whole episode, "
            "`MIN_START_S,MAX_START_S,MIN_LEN_S,MAX_LEN_S` [s] drawn per episode (e.g. `1,6,1,4`); "
            "reported as `..._blackout_<camera>_seg<min_start>-<max_start>s<min_len>-<max_len>s`."
        ),
    )
    p.add_argument(
        "--eval-tee-color",
        default=None,
        help=(
            "With `--evaluate-checkpoints`: the tee rendered in this colour in every episode (push_t, "
            "`green`, `black` or `r,g,b` in [0, 1]; the tee-colour randomization off), reported as "
            "`..._tee_<name>`. Combines with `--eval-dr-seed` / `--eval-camera-blackout`."
        ),
    )
    p.add_argument(
        "--eval-goal-estimator",
        default=None,
        help=(
            "With `--evaluate-checkpoints` of a BC student with the `goal_pose` state term: the ClearML "
            "task of a goal estimator (`scripts.goal_estimator.train`). The student gets the goal read "
            "from the scene camera and latched over the episode instead of the true one, reported as "
            "`..._goal_estimated`."
        ),
    )
    p.add_argument(
        "--eval-tag",
        default=None,
        help=(
            "With `--evaluate-checkpoints`: appended to the reported titles (`..._<tag>`), so a "
            "re-evaluation doesn't overwrite the series of the same condition (e.g. the training's "
            "own nominal `policy_eval_final_last`). Only the names change."
        ),
    )

    if extra_argparser is not None:
        extra_argparser(p)

    args = p.parse_args(argv[1:])

    if args.algorithm == Algorithm.RL and (
        args.load_bc_task_id is not None or args.load_bc_model_id is not None
    ):
        get_logger("ArgsParser").warning(
            "`--load-bc-task-id` and `--load-bc-model-id` are ignored with "
            "`--algorithm rl`. Continuing in 5 s..."
        )
        time.sleep(5)

    return LaunchArgs(
        config_path=args.config,
        experiment_name=args.exp_name,
        disable_headless=args.vis,
        num_envs=args.num_envs,
        episode_length_s=args.episode_length_s,
        project_name=args.project_name,
        enable_plotjuggler=args.plotjuggler,
        max_iterations=args.max_iterations,
        algorithm=args.algorithm,
        load_rl_task_id=args.load_rl_task_id,
        load_rl_model_id=args.load_rl_model_id,
        load_bc_task_id=args.load_bc_task_id,
        load_bc_model_id=args.load_bc_model_id,
        resume=args.resume,
        enforce_current_config=args.enforce_current_config,
        control_type=args.control,
        env_name=args.env,
        env_specific_dict=args.env_dict,
        ignore_env_dict_validation=args.ignore_env_dict_validation,
        calibration_move=args.calibration_move,
        calibration_move_cartesian=args.calibration_move_cart,
        calibration_steps=args.calibration_steps,
        visualize_camera=args.visualize_camera,
        disable_cameras=args.disable_cameras,
        debug_enable=args.debug_enable,
        debug_preview_vis_obs=args.debug_vis_preview,
        debug_record_vis_obs=args.debug_record_vis_obs,
        debug_record_dir=args.debug_record_dir,
        enable_recording=args.record,
        video_path=args.video_path,
        load_from_pickle=args.load_from_pickle,
        bc_all_checkpoints=args.bc_all_checkpoints,
        bc_eval_every=args.bc_eval_every,
        preview_checkpoints=args.preview_checkpoints,
        seed=args.seed,
        _args_raw=args,
        evaluate_checkpoints=args.evaluate_checkpoints,
        eval_episodes=args.eval_episodes,
        eval_dr_seed=args.eval_dr_seed,
        eval_camera_blackout=args.eval_camera_blackout,
        eval_blackout_fill=args.eval_blackout_fill,
        eval_blackout_segment=args.eval_blackout_segment,
        eval_tag=args.eval_tag,
        eval_tee_color=args.eval_tee_color,
        eval_goal_estimator=args.eval_goal_estimator,
    )
