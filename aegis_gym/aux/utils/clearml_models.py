import re
from collections.abc import Iterator
from contextlib import contextmanager
from enum import IntEnum
from pathlib import Path
from urllib.parse import unquote, urlparse

from clearml import InputModel, Model, Task
from clearml.binding.artifacts import Artifact
from clearml.binding.frameworks import WeightsFileHandler

from aegis_gym.aux.logging import get_logger
from aegis_gym.aux.logging.clearml_writer import CHECKPOINT_MODEL_TAG

_LOGGER_NAME = "ClearmlModels"


class _Source(IntEnum):
    """Where a checkpoint is taken from, by preference."""

    MODEL = 0  # the uploaded output model
    ARTIFACT = 1  # the artifact of an older run
    LOCAL_FILE = 2  # the `file://` output model of an older run, on this machine


class ClearMLCheckpoints:
    """
    The checkpoints of a ClearML training task, its output models and artifacts fetched once
    (every `task.models` queries the server).

    The checkpoints are the task's output models (see `ClearMLLogWriter.save_model()`). The older
    runs uploaded them as the task's artifacts: their output models, registered by the
    `torch.save()` binding, either duplicate the artifacts or refer to the training machine's file
    only (`file://`). The artifacts are named after their files as the models are: the older BC
    runs named the artifact of `checkpoint_0050.pt` `model_50`. A checkpoint is taken from its
    uploaded model, otherwise its artifact, and only as the last resort from its model's local
    file: the log directory isn't unique to a run (`/tmp/aegis_gym_logs_<user>/<exp>_<alg>`), a
    later run on this machine may have overwritten the file.
    """

    def __init__(self, task: Task) -> None:
        self.task = task
        self._models = _output_models(task)
        self._artifacts = _checkpoint_artifacts(task)

    def list_checkpoints(self, prefix: str = "model") -> list[tuple[int, str]]:
        """The (iteration, name) of the available `<prefix>_<N>` checkpoints by iteration, one
        per iteration (`checkpoint_50` or `checkpoint_0050`), e.g. without the `model_best`."""
        pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
        by_iteration: dict[int, tuple[_Source, str]] = {}
        for name in {*self._models, *self._artifacts}:
            match = pattern.match(name)
            # resolved only for the matching names: it may check the model's local file
            source = None if match is None else self._source(name)
            if source is None:
                continue
            candidate = (source, name)
            iteration = int(match.group(1))
            by_iteration[iteration] = min(
                by_iteration.get(iteration, candidate), candidate
            )
        return [
            (iteration, name) for iteration, (_, name) in sorted(by_iteration.items())
        ]

    def __contains__(self, name: str) -> bool:
        """Whether the checkpoint `name` (e.g. `model_best`) is available."""
        return self._source(name) is not None

    def get_local_copy(self, name: str) -> Path:
        """The local copy of the checkpoint `name`."""
        logger = get_logger(_LOGGER_NAME)
        model = self._models.get(name)
        if model is not None and _is_uploaded(model):
            local_path = model.get_local_copy(raise_on_error=False)
            if local_path:
                return Path(local_path)
            logger.warning(
                f"Failed to download the model '{name}' ({model.id}), trying the artifact"
            )
        if name in self._artifacts:
            _, artifact = self._artifacts[name]
            local_path = artifact.get_local_copy()
            if local_path:
                return Path(local_path)
        local_file = _local_file(model)
        if local_file is not None:
            logger.warning(
                f"The checkpoint '{name}' of the ClearML task {self.task.id} is the local file "
                f"{local_file} only, possibly overwritten by a later run"
            )
            return local_file
        raise FileNotFoundError(
            f"Failed to download the checkpoint '{name}' of the ClearML task {self.task.id}"
        )

    def get_input_model(self, name: str) -> InputModel:
        """The ClearML model of the checkpoint `name`: its output model, the artifact of an older
        run as a model (see `import_checkpoint_artifact()`)."""
        source = self._source(name)
        if source is None:
            raise FileNotFoundError(
                f"The ClearML task {self.task.id} has no checkpoint '{name}'"
            )
        if source == _Source.ARTIFACT:
            artifact_name, _ = self._artifacts[name]
            return import_checkpoint_artifact(self.task, artifact_name)
        return InputModel(model_id=self._models[name].id)

    def _source(self, name: str) -> _Source | None:
        """Where the checkpoint `name` is taken from, None if it's not available."""
        model = self._models.get(name)
        if model is not None and _is_uploaded(model):
            return _Source.MODEL
        if name in self._artifacts:
            return _Source.ARTIFACT
        if _local_file(model) is not None:
            return _Source.LOCAL_FILE
        return None


def _output_models(task: Task) -> dict[str, Model]:
    """The task's output models by their names in the task (`model_100`, `model_best`, ...)."""
    output = task.models["output"]
    # a list of the models, also a mapping of their names
    return dict(zip(output.keys(), output, strict=True))


def _checkpoint_artifacts(task: Task) -> dict[str, tuple[str, Artifact]]:
    """The (name, artifact) of the task's artifacts by the names of their files
    (`checkpoint_0050.pt`: `checkpoint_0050`), the checkpoints' names."""
    return {
        _url_path(artifact.url).stem: (name, artifact)
        for name, artifact in task.artifacts.items()
        if artifact.url
    }


def _is_uploaded(model: Model) -> bool:
    """Whether the model's file is uploaded, not a training machine's file (`file://`)."""
    url = model.url or ""
    return bool(url) and not url.startswith("file://")


def _local_file(model: Model | None) -> Path | None:
    """The model's `file://` file, if it exists on this machine."""
    url = (model.url if model is not None else None) or ""
    if not url.startswith("file://"):
        return None
    path = _url_path(url)
    return path if path.exists() else None


def _url_path(url: str) -> Path:
    return Path(unquote(urlparse(url).path))


@contextmanager
def checkpoint_input_model(
    name: str,
    clearml_task_id: str | None = None,
    clearml_model_id: str | None = None,
    clearml_artifact_name: str = "model",
) -> Iterator[InputModel | None]:
    """
    Connects the ClearML checkpoint loaded within the context to the current task as its input
    model `name`, see `connect_checkpoint_input_model()`. ClearML's `torch.load()` binding is
    suspended meanwhile, otherwise it would connect the loaded file once more, as an anonymous
    "Imported by <task>" model. Without the ClearML checkpoint (a local one) the binding is kept.
    """
    model = connect_checkpoint_input_model(
        name=name,
        clearml_task_id=clearml_task_id,
        clearml_model_id=clearml_model_id,
        clearml_artifact_name=clearml_artifact_name,
    )
    if model is None:
        yield None
        return
    with without_clearml_load_binding():
        yield model


@contextmanager
def without_clearml_load_binding() -> Iterator[None]:
    """Suspends ClearML's `torch.load()` binding, which connects every loaded file to the current
    task as an input model (an anonymous "Imported by <task>" one, if the file isn't a model's)."""
    handle = WeightsFileHandler.add_pre_callback(_skip_load_binding)
    try:
        yield
    finally:
        WeightsFileHandler.remove_pre_callback(handle)


def connect_checkpoint_input_model(
    name: str,
    clearml_task_id: str | None = None,
    clearml_model_id: str | None = None,
    clearml_artifact_name: str = "model",
) -> InputModel | None:
    """
    Connects the checkpoint resolved as in `resolve_checkpoint()` to the current task as its input
    model `name`: the ClearML model `clearml_model_id` as is, otherwise the model of the latest
    `<clearml_artifact_name>_<N>` checkpoint of the task `clearml_task_id` (see
    `ClearMLCheckpoints.get_input_model()`). Failures are only logged, the training doesn't
    depend on them.
    """
    task = Task.current_task()
    if task is None or (clearml_task_id is None and clearml_model_id is None):
        return None
    logger = get_logger(_LOGGER_NAME)
    try:
        if clearml_model_id is not None:
            model = InputModel(model_id=clearml_model_id)
        else:
            checkpoints = ClearMLCheckpoints(Task.get_task(task_id=clearml_task_id))
            listed = checkpoints.list_checkpoints(clearml_artifact_name)
            if not listed:
                return None
            _, checkpoint_name = listed[-1]
            model = checkpoints.get_input_model(checkpoint_name)
        # it's the model loaded from the launch args, also under the ClearML agent
        model.connect(task=task, name=name, ignore_remote_overrides=True)
    except Exception as err:  # noqa: BLE001 (the SDK and the server errors alike)
        logger.warning(f"Failed to connect the input model '{name}': {err}")
        return None
    logger.info(f"Connected the input model '{name}': {model.name} ({model.id})")
    return model


def import_checkpoint_artifact(source_task: Task, artifact_name: str) -> InputModel:
    """
    The ClearML model of the checkpoint artifact `artifact_name` of the `source_task` (an older
    run, which uploaded the checkpoints as the artifacts), named and described after it, in its
    project and linked to it as the task that created the model (with the `source_task_id`,
    `source_task_name`, `artifact` and `iteration` metadata).

    The model of the artifact's URL is reused if it exists, e.g. imported by an earlier run as an
    anonymous "Imported by <task>" model, and described the same way (unless it's published).
    """
    artifact = source_task.artifacts[artifact_name]
    model = InputModel.import_model(weights_url=artifact.url, framework="PyTorch")
    if model.published:
        return model

    iteration = artifact_name.rsplit("_", maxsplit=1)[-1]
    tags = [CHECKPOINT_MODEL_TAG, f"source_task:{source_task.id}"]
    # the backend model, the public setters update the fields one request each and miss the task
    model._get_base_model().update(
        name=f"{source_task.name} / {artifact_name}",
        comment=(
            f"Checkpoint `{artifact_name}` (artifact) of the ClearML task '{source_task.name}' "
            f"({source_task.id}):\n{source_task.get_output_log_web_page()}"
        ),
        tags=list(dict.fromkeys([*(model.tags or []), *tags])),
        task_id=source_task.id,
        project_id=source_task.project,
    )
    model.set_all_metadata(
        {
            "source_task_id": {"value": source_task.id, "type": "str"},
            "source_task_name": {"value": source_task.name, "type": "str"},
            "artifact": {"value": artifact_name, "type": "str"},
            "iteration": {"value": iteration, "type": "int"},
        },
        replace=False,
    )
    return model


def _skip_load_binding(
    callback_type: WeightsFileHandler.CallbackType,
    model_info: WeightsFileHandler.ModelInfo,
) -> WeightsFileHandler.ModelInfo | None:
    """`WeightsFileHandler` pre-callback skipping the model registration of the loaded files."""
    if callback_type == WeightsFileHandler.CallbackType.load:
        return None
    return model_info


def link_teacher_task(task: Task, teacher_task_id: str) -> None:
    """
    Links the BC `task` to the ClearML task of its RL teacher: as its parent (the lineage in the
    ClearML UI) and with the `rl_teacher:task/<ID>` tag, which is kept also when a resume of the BC
    replaces the parent with the resumed task.
    """
    task.set_parent(teacher_task_id)
    task.add_tags([f"rl_teacher:task/{teacher_task_id}"])
