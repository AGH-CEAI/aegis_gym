import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from clearml import Model, Task
from natsort import natsorted
from torch import nn

from aegis_gym.aux.logging import get_logger
from aegis_gym.config import LaunchArgs
from aegis_gym.config.types import Algorithm, Checkpoint, ExpConfig
from aegis_gym.envs import BaseEnv
from aegis_gym.runners import BehaviorCloningRunner, OnPolicyRunner

from .clearml_models import (
    ClearMLCheckpoints,
    checkpoint_input_model,
)

_LOGGER_NAME = "PolicyLoader"


def checkpoint_prefix(algorithm: Algorithm) -> str:
    """The `<prefix>` of the algorithm's `<prefix>_<N>` checkpoints, the files and the models."""
    return "checkpoint" if algorithm == Algorithm.BC else "model"


def load_policy(
    env: BaseEnv,
    cfg: ExpConfig,
    alg: Algorithm | None = None,
    input_model_name: str | None = None,
) -> Callable:
    """
    The `--load-rl/bc-*` policy, its ClearML checkpoint connected to the current task as the input
    model `input_model_name` (by default `<algorithm>_policy`).
    """
    args: LaunchArgs = cfg.args

    algorithm = alg or cfg.args.algorithm

    policy_args = {
        "env": env,
        "cfg": cfg,
        "exp_name": args.experiment_name,
        "clearml_artifact_name": checkpoint_prefix(algorithm),
        "input_model_name": input_model_name or f"{algorithm!s}_policy",
    }

    if algorithm == Algorithm.RL:
        policy_args["clearml_task_id"] = args.load_rl_task_id
        policy_args["clearml_model_id"] = args.load_rl_model_id
        return load_rl_policy(**policy_args)
    if algorithm == Algorithm.BC:
        policy_args["clearml_task_id"] = args.load_bc_task_id
        policy_args["clearml_model_id"] = args.load_bc_model_id
        policy = load_bc_policy(**policy_args)
        policy.eval()
        return policy
    raise ValueError("Unknown learning method")


def load_rl_policy(
    env: Any,
    cfg: ExpConfig,
    exp_name: str | None = None,
    clearml_task_id: str | None = None,
    clearml_model_id: str | None = None,
    clearml_artifact_name: str = "model",
    input_model_name: str = "rl_policy",
) -> nn.Module:
    logger = get_logger(_LOGGER_NAME)
    logger.info("Resolving RL checkpoint")
    log_dir = cfg.logger_cfg.local_log_dir
    last_ckpt = resolve_checkpoint(
        exp_name=exp_name,
        log_dir=log_dir,
        clearml_task_id=clearml_task_id,
        clearml_model_id=clearml_model_id,
        clearml_artifact_name=clearml_artifact_name,
        local_checkpoint_pattern=r"model_\d+\.pt",
    )
    logger.info(f"Resolved RL checkpoint path: {last_ckpt}")

    runner = OnPolicyRunner(
        env=env,
        cfg=cfg,
    )
    with checkpoint_input_model(
        name=input_model_name,
        clearml_task_id=clearml_task_id,
        clearml_model_id=clearml_model_id,
        clearml_artifact_name=clearml_artifact_name,
    ):
        runner.load(last_ckpt)
    logger.info("Loaded RL checkpoint")
    return runner.get_inference_policy(device=cfg.get_device())


def load_bc_policy(
    env: Any,
    cfg: ExpConfig,
    exp_name: str | None = None,
    log_dir: Path | None = None,
    clearml_task_id: str | None = None,
    clearml_model_id: str | None = None,
    clearml_artifact_name: str = "model",
    input_model_name: str = "bc_policy",
) -> nn.Module:
    logger = get_logger(_LOGGER_NAME)
    logger.info("Resolving BC checkpoint")
    last_ckpt = resolve_checkpoint(
        exp_name=exp_name,
        log_dir=log_dir,
        clearml_task_id=clearml_task_id,
        clearml_model_id=clearml_model_id,
        clearml_artifact_name=clearml_artifact_name,
        local_checkpoint_pattern=r"checkpoint_\d+\.pt",
    )
    logger.info(f"Resolved BC checkpoint path: {last_ckpt}")

    bc_runner = BehaviorCloningRunner(
        env=env,
        cfg=cfg,
        teacher=None,
    )
    with checkpoint_input_model(
        name=input_model_name,
        clearml_task_id=clearml_task_id,
        clearml_model_id=clearml_model_id,
        clearml_artifact_name=clearml_artifact_name,
    ):
        bc_runner.load(last_ckpt)
    logger.info("Loaded BC checkpoint")
    # the BatchNorm running statistics of the training, not the statistics of the acting batch
    return bc_runner.get_inference_policy(device=cfg.get_device()).eval()


def resolve_checkpoint(
    exp_name: str | None = None,
    log_dir: Path | None = None,
    clearml_task_id: str | None = None,
    clearml_model_id: str | None = None,
    clearml_artifact_name: str = "model",
    local_checkpoint_pattern: str = r"model_\d+\.pt",
) -> Path:
    logger = get_logger(_LOGGER_NAME)
    logger.info("Resolving method and path to load the policy model")

    if clearml_model_id is not None:
        logger.info(f"Loading from ClearML model {clearml_model_id}")
        ckpt = get_clearml_model_weights(clearml_model_id)
        logger.info(f"Resolved ClearML model {clearml_model_id} to {ckpt}")
        return ckpt

    if clearml_task_id is not None:
        logger.info(f"Loading from ClearML task {clearml_task_id}")
        ckpt = Path(
            get_latest_clearml_checkpoint(clearml_task_id, clearml_artifact_name)
        )
        logger.info(f"Resolved ClearML task {clearml_task_id} to {ckpt}")
        return ckpt

    logger.info("Loading from local file system")
    if log_dir is None and exp_name is None:
        raise ValueError(
            "Cannot resolve a checkpoint: provide log_dir, exp_name, "
            "clearml_model_id, or clearml_task_id."
        )
    resolved_log_dir = log_dir or Path("logs") / f"{exp_name}_rl"
    ckpt = resolve_latest_local_checkpoint(resolved_log_dir, local_checkpoint_pattern)
    logger.info(f"Resolved local checkpoint → {ckpt}")
    return ckpt


def get_clearml_model_weights(clearml_model_id: str) -> Path:
    """
    Return the local path of the ClearML model weights.

    The checkpoint models of the older runs, registered by the `torch.save()` binding, may keep
    the `file://` URL of the training machine (e.g. in `/tmp`), their tasks uploaded the
    checkpoints as the artifacts. Such a model is taken from its source task's checkpoint of the
    same file name (see `ClearMLCheckpoints`), otherwise from its local file if it exists.
    """
    logger = get_logger(_LOGGER_NAME)
    clearml_model = Model(model_id=clearml_model_id)
    url = clearml_model.url or ""
    if not url.startswith("file://"):
        return Path(clearml_model.get_weights(raise_on_error=True))

    local_path = Path(unquote(urlparse(url).path))
    if clearml_model.task:
        logger.info(
            f"Model {clearml_model_id} refers to a local file, looking for the checkpoint "
            f"'{local_path.stem}' of its source task {clearml_model.task}"
        )
        checkpoints = ClearMLCheckpoints(Task.get_task(task_id=clearml_model.task))
        if local_path.stem in checkpoints:
            return checkpoints.get_local_copy(local_path.stem)
    if local_path.exists():
        logger.warning(
            f"Model {clearml_model_id} isn't a checkpoint of its source task, using the local "
            f"file {local_path}, possibly overwritten by a later run"
        )
        return local_path
    raise FileNotFoundError(
        f"Model {clearml_model_id} points to the missing local file {local_path} and its "
        f"source task {clearml_model.task} has no checkpoint '{local_path.stem}'"
    )


def get_latest_clearml_checkpoint(
    clearml_task_id: str, clearml_artifact_name: str
) -> str:
    """
    The local path of the task's latest `<clearml_artifact_name>_<N>` checkpoint (e.g.
    'model_100'), see `ClearMLCheckpoints`.
    """
    logger = get_logger(_LOGGER_NAME)
    logger.info(
        f"Loading the latest checkpoint from ClearML task ID: {clearml_task_id}"
    )
    checkpoints = ClearMLCheckpoints(Task.get_task(task_id=clearml_task_id))
    matched = checkpoints.list_checkpoints(prefix=clearml_artifact_name)
    if not matched:
        raise FileNotFoundError(
            f"No checkpoints '{clearml_artifact_name}_<N>' found in task {clearml_task_id}."
        )

    for iteration, name in matched:
        logger.info(f"Found checkpoint: {name} (iter {iteration})")

    latest_iter, latest_name = matched[-1]
    logger.info(f"Selecting latest: {latest_name} (iter {latest_iter})")
    return str(checkpoints.get_local_copy(latest_name))


def resolve_latest_local_checkpoint(log_dir: Path, r_pattern: str) -> Path:
    if not log_dir.exists():
        raise FileNotFoundError(f"Log directory {log_dir} does not exist")

    checkpoint_files = [f for f in log_dir.iterdir() if re.match(r_pattern, f.name)]
    if not checkpoint_files:
        raise FileNotFoundError(
            f"No checkpoint files matching '{r_pattern}' found in {log_dir}"
        )

    *_, last_ckpt = natsorted(checkpoint_files)
    return last_ckpt


def get_bc_checkpoints(
    log_dir: Path | None = None,
    clearml_task_id: str | None = None,
    clearml_model_id: str | None = None,
    clearml_artifact_name: str = "model",
) -> list[Checkpoint]:
    """
    Returns sorted list of all BC checkpoints.
    """
    logger = get_logger(_LOGGER_NAME)
    if clearml_model_id is not None:
        logger.info(f"Loading from ClearML model {clearml_model_id}")
        ckpt = get_clearml_model_weights(clearml_model_id)
        logger.info(f"Resolved ClearML model {clearml_model_id} to {ckpt}")
        return [Checkpoint(0, ckpt)]

    if clearml_task_id is not None:
        logger.info(
            f"Loading all BC checkpoints from ClearML task ID: {clearml_task_id}"
        )
        checkpoints = ClearMLCheckpoints(Task.get_task(task_id=clearml_task_id))
        results = [
            Checkpoint(chk_iter, checkpoints.get_local_copy(name))
            for chk_iter, name in checkpoints.list_checkpoints(
                prefix=clearml_artifact_name
            )
        ]
        if not results:
            raise FileNotFoundError(
                f"No checkpoints '{clearml_artifact_name}_<N>' found in task {clearml_task_id}"
            )

        for ckpt in results:
            logger.info(f"Found checkpoint: {ckpt.path.name} (iter {ckpt.step})")
        return results

    if log_dir is not None:
        logger.info(f"Loading all BC checkpoints from local filesystem: {log_dir}")
        if not log_dir.exists():
            raise FileNotFoundError(f"Log directory {log_dir} does not exist")
        pattern = re.compile(r"checkpoint_(\d+)\.pt")
        matched: set[Checkpoint] = set()
        for file_path in log_dir.iterdir():
            m = pattern.match(file_path.name)
            if not m:
                continue
            matched.add(Checkpoint(int(m.group(1)), file_path))
        if not matched:
            raise FileNotFoundError(
                f"No BC checkpoint files matching 'checkpoint_<N>.pt' found in {log_dir}"
            )
        results = sorted(matched)
        for ckpt in results:
            logger.info(f"Found checkpoint: {ckpt.path.name} (iter {ckpt.step})")
        return results

    raise ValueError("Cannot resolve a checkpoint")
