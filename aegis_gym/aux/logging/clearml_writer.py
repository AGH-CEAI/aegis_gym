import os
import pathlib
import re
from dataclasses import asdict
from typing import Any

from clearml import OutputModel, Task
from rsl_rl.utils import LogWriter
from torch.utils.tensorboard import SummaryWriter

from aegis_gym.aux.logging.logging_config import get_logger

CHECKPOINT_MODEL_TAG = "checkpoint"
_LOGGER_NAME = "ClearMLLogWriter"
# the checkpoint of an iteration (`model_100`, `checkpoint_0050`), written once
_ITERATION_CHECKPOINT = re.compile(r"_\d+$")


class ClearMLLogWriter(LogWriter):
    def __init__(
        self,
        log_dir: str,
        project_name: str,
        log_cfg_as_hyperparams: bool = True,
        flush_secs: int = 10,
    ) -> None:
        self._tb = SummaryWriter(log_dir=log_dir, flush_secs=flush_secs)
        self._log_cfg_as_hyperparams = log_cfg_as_hyperparams

        self.task = Task.current_task() or Task.init(
            project_name=project_name,
            task_name=os.path.split(log_dir)[-1],
            # the checkpoints are registered by `save_model()`, not on every `torch.save()`
            auto_connect_frameworks={"tensorboard": False, "pytorch": False},
            reuse_last_task_id=False,
        )
        ensure_output_destination(self.task)
        self._checkpoint_models: dict[str, OutputModel] = {}

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        if tag.endswith("/time"):
            return

        self._tb.add_scalar(tag, scalar_value, global_step=global_step)
        self.task.get_logger().report_scalar(
            tag, "series", scalar_value, iteration=global_step
        )

    def store_config(self, env_cfg: dict | Any, train_cfg: dict) -> None:
        if not self._log_cfg_as_hyperparams:
            return

        runner_cfg = dict(train_cfg)
        for section in ("actor", "critic", "algorithm"):
            runner_cfg.pop(section, None)

        if isinstance(env_cfg, dict):
            env_dict = env_cfg
        else:
            env_dict = (
                env_cfg.to_dict() if hasattr(env_cfg, "to_dict") else asdict(env_cfg)
            )

        self.task.connect(runner_cfg, name="runner_cfg")
        self.task.connect(train_cfg.get("actor", {}), name="actor_cfg")
        self.task.connect(train_cfg.get("critic", {}), name="critic_cfg")
        self.task.connect(train_cfg.get("algorithm", {}), name="alg_cfg")
        self.task.connect(env_dict, name="env_cfg")

    def save_model(self, model_path: str, it: int) -> None:
        """
        Registers the checkpoint as the task's output model named after its file (`model_<N>`,
        `checkpoint_<N>`, `model_best`), uploaded to the task's output destination in the
        background. A checkpoint saved again under the same name (`model_best`) updates its model,
        uploaded before returning: the next save would overwrite the file being uploaded. A failed
        upload is only logged, the training doesn't depend on it.
        """
        path = pathlib.Path(model_path)
        model = self._checkpoint_models.get(path.stem)
        if model is None:
            model = OutputModel(
                task=self.task,
                name=f"{self.task.name} / {path.stem}",
                framework="PyTorch",
                tags=[CHECKPOINT_MODEL_TAG],
            )
            self._checkpoint_models[path.stem] = model
        try:
            model.update_weights(
                weights_filename=str(path),
                iteration=it,
                # the local file is still used by the resume and the evaluation
                auto_delete_file=False,
                # otherwise every update prepends a line to the model's description
                update_comment=False,
                async_enable=_ITERATION_CHECKPOINT.search(path.stem) is not None,
            )
        except Exception as err:  # noqa: BLE001 (the SDK and the storage errors alike)
            get_logger(_LOGGER_NAME).warning(
                f"Failed to upload the checkpoint '{path.stem}': {err}"
            )

    def save_file(self, path: str) -> None:
        self.task.upload_artifact(name=os.path.basename(path), artifact_object=path)

    def save_video(self, video: pathlib.Path, it: int) -> None:
        self.task.get_logger().report_media(
            title="policy", series="rollout", iteration=it, local_path=str(video)
        )

    def stop(self) -> None:
        self._tb.flush()


def ensure_output_destination(task: Task) -> None:
    """
    Uploads the task's output models to the default destination (`default_output_uri` of the
    `clearml.conf`, otherwise the files server), unless the task has its own: without one, a model
    only refers to the local file (`file://`). Set on the task itself, since under the ClearML
    agent the `Task.init(output_uri=...)` argument is ignored. If the destination isn't writable,
    it's only logged: the models refer to the local files then, the training goes on.
    """
    if task.output_uri:
        return
    try:
        task.output_uri = True
    except Exception as err:  # noqa: BLE001 (the SDK and the storage errors alike)
        get_logger(_LOGGER_NAME).warning(
            f"The ClearML output destination isn't available, the checkpoints won't be "
            f"uploaded: {err}"
        )
