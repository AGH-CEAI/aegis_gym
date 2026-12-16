from collections import OrderedDict
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock
from urllib.parse import quote

import pytest
from clearml.backend_interface.task.models import ModelsList
from clearml.binding.frameworks import WeightsFileHandler

from aegis_gym.aux.utils import checkpoint_prefix, clearml_models, utils
from aegis_gym.aux.utils.clearml_models import (
    ClearMLCheckpoints,
    checkpoint_input_model,
    connect_checkpoint_input_model,
    import_checkpoint_artifact,
    link_teacher_task,
    without_clearml_load_binding,
)
from aegis_gym.config.types import Algorithm

_MODULE = "aegis_gym.aux.utils.clearml_models"


def _artifact(url: str) -> MagicMock:
    return MagicMock(url=url, **{"get_local_copy.return_value": f"/cache{url[13:]}"})


def _model(model_id: str, url: str) -> MagicMock:
    model = MagicMock(id=model_id, url=url)
    model.get_local_copy.return_value = f"/cache/{model_id}.pt"
    return model


def _source_task(
    artifacts: dict[str, MagicMock] | None = None,
    output_models: dict[str, MagicMock] | None = None,
) -> MagicMock:
    """A training task of an older run by default: the checkpoints are its artifacts only."""
    task = MagicMock(id="rl_task_id", project="rl_project_id")
    task.name = "PUSH_T_TRAIN_rl"
    task.artifacts = (
        {
            "model_100": _artifact("https://files/rl/model_100.pt"),
            "model_1000": _artifact("https://files/rl/model_1000.pt"),
            "model_best": _artifact("https://files/rl/model_best.pt"),
        }
        if artifacts is None
        else artifacts
    )
    task.models = {"output": ModelsList(OrderedDict(output_models or {}))}
    task.get_output_log_web_page.return_value = "https://clearml/rl_task_id/output/log"
    return task


def _current_task() -> MagicMock:
    """A training task of the current runs: the checkpoints are its output models only."""
    return _source_task(
        artifacts={"git_diff.txt": _artifact("https://files/rl/git_diff.txt")},
        output_models={
            "model_100": _model("m100", "https://files/rl/models/model_100.pt"),
            "model_1000": _model("m1000", "https://files/rl/models/model_1000.pt"),
            "model_best": _model("mbest", "https://files/rl/models/model_best.pt"),
        },
    )


def _task_with_local_models() -> MagicMock:
    """An older run outside of the agent: its models refer to the training machine's files."""
    return _source_task(
        output_models={
            "model_100": _model("m100", "file:///tmp/missing_logs/model_100.pt"),
            "model_1000": _model("m1000", "file:///tmp/missing_logs/model_1000.pt"),
        },
    )


@pytest.mark.parametrize(
    "task", [_source_task(), _current_task(), _task_with_local_models()]
)
def test_checkpoints_are_listed_by_iteration(task):
    checkpoints = ClearMLCheckpoints(task)

    assert checkpoints.list_checkpoints() == [(100, "model_100"), (1000, "model_1000")]
    assert checkpoints.list_checkpoints(prefix="checkpoint") == []


@pytest.mark.parametrize(
    ("algorithm", "file_name"),
    [(Algorithm.RL, "model_1000.pt"), (Algorithm.BC, "checkpoint_1000.pt")],
)
def test_checkpoints_of_each_algorithm_are_listed(algorithm, file_name):
    name = Path(file_name).stem  # the checkpoint file of `OnPolicyRunner` / `BCRunner`
    task = _source_task(
        artifacts={}, output_models={name: _model("m", f"https://files/{file_name}")}
    )

    assert ClearMLCheckpoints(task).list_checkpoints(checkpoint_prefix(algorithm)) == [
        (1000, name)
    ]


def test_bc_checkpoints_are_listed_by_their_prefix():
    task = _source_task(
        artifacts={"policy_eval_final_best": _artifact("https://files/bc/eval.csv")},
        output_models={
            "checkpoint_0050": _model(
                "c50", "https://files/bc/models/checkpoint_0050.pt"
            ),
            "model_best": _model("best", "https://files/bc/models/model_best.pt"),
            "Output Model #2": _model("other", "https://files/bc/models/other.pt"),
        },
    )
    checkpoints = ClearMLCheckpoints(task)

    assert checkpoints.list_checkpoints(prefix="checkpoint") == [
        (50, "checkpoint_0050")
    ]
    assert "model_best" in checkpoints
    assert "checkpoint_0100" not in checkpoints


def test_checkpoint_of_an_iteration_is_listed_once():
    task = _source_task(
        artifacts={"model_50": _artifact("https://files/bc/model_50/checkpoint_50.pt")},
        output_models={
            "checkpoint_0050": _model(
                "c50", "https://files/bc/models/checkpoint_0050.pt"
            )
        },
    )

    # the uploaded model is preferred to the artifact
    assert ClearMLCheckpoints(task).list_checkpoints(prefix="checkpoint") == [
        (50, "checkpoint_0050")
    ]


def test_checkpoints_of_an_older_bc_run_are_named_after_their_files(import_model):
    # the older BC runs named the artifacts `model_<N>`, their models are `checkpoint_<N>`
    task = _source_task(
        artifacts={
            "model_50": _artifact("https://files/bc/model_50/checkpoint_0050.pt"),
            "model_100": _artifact("https://files/bc/model_100/checkpoint_0100.pt"),
            "model_best": _artifact("https://files/bc/model_best/model_best.pt"),
        }
    )
    checkpoints = ClearMLCheckpoints(task)

    assert checkpoints.list_checkpoints(checkpoint_prefix(Algorithm.BC)) == [
        (50, "checkpoint_0050"),
        (100, "checkpoint_0100"),
    ]
    assert checkpoints.list_checkpoints(checkpoint_prefix(Algorithm.RL)) == []
    assert "model_best" in checkpoints
    assert checkpoints.get_local_copy("checkpoint_0100") == Path(
        "/cache/bc/model_100/checkpoint_0100.pt"
    )
    checkpoints.get_input_model("checkpoint_0100")
    import_model.assert_called_once_with(
        weights_url="https://files/bc/model_100/checkpoint_0100.pt", framework="PyTorch"
    )
    assert import_model.return_value._get_base_model().update.call_args.kwargs[
        "name"
    ] == ("PUSH_T_TRAIN_rl / model_100")


def test_models_and_artifacts_are_fetched_once():
    # `task.models` queries the server on every access
    task = _current_task()
    models = PropertyMock(return_value=task.models)
    type(task).models = models
    checkpoints = ClearMLCheckpoints(task)

    checkpoints.list_checkpoints()
    assert "model_best" in checkpoints
    checkpoints.get_local_copy("model_100")
    checkpoints.get_local_copy("model_1000")

    assert models.call_count == 1


def test_checkpoint_is_downloaded_from_its_model():
    task = _current_task()

    assert ClearMLCheckpoints(task).get_local_copy("model_1000") == Path(
        "/cache/m1000.pt"
    )


def test_checkpoint_of_an_older_run_is_downloaded_from_its_artifact():
    for task in (_source_task(), _task_with_local_models()):
        assert ClearMLCheckpoints(task).get_local_copy("model_1000") == Path(
            "/cache/rl/model_1000.pt"
        )
        task.models["output"].get(
            "model_1000", MagicMock()
        ).get_local_copy.assert_not_called()


def _local_model_task(tmp_path: Path, artifacts: dict | None = None) -> MagicMock:
    """An older run outside of the agent, its checkpoint file is on this machine."""
    weights = tmp_path / "logs dir" / "model_100.pt"
    weights.parent.mkdir()
    weights.touch()
    model = _model("m100", f"file://{quote(str(weights))}")
    return _source_task(artifacts=artifacts or {}, output_models={"model_100": model})


def test_artifact_is_preferred_to_a_local_model_file(tmp_path):
    # the log directory isn't unique to a run, a later run may have overwritten the file
    task = _local_model_task(
        tmp_path, artifacts={"model_100": _artifact("https://files/rl/model_100.pt")}
    )

    assert ClearMLCheckpoints(task).get_local_copy("model_100") == Path(
        "/cache/rl/model_100.pt"
    )


def test_local_model_file_is_the_last_resort(tmp_path, monkeypatch):
    input_model = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.InputModel", input_model)
    checkpoints = ClearMLCheckpoints(_local_model_task(tmp_path))

    assert checkpoints.list_checkpoints() == [(100, "model_100")]
    assert checkpoints.get_local_copy("model_100") == (
        tmp_path / "logs dir" / "model_100.pt"
    )
    checkpoints.get_input_model("model_100")
    input_model.assert_called_once_with(model_id="m100")


def test_model_without_its_file_is_not_a_checkpoint():
    task = _source_task(
        artifacts={},
        output_models={
            "model_best": _model("best", "file:///tmp/missing_logs/model_best.pt")
        },
    )
    checkpoints = ClearMLCheckpoints(task)

    assert "model_best" not in checkpoints
    assert checkpoints.list_checkpoints() == []
    with pytest.raises(FileNotFoundError, match="model_best"):
        checkpoints.get_local_copy("model_best")


def test_artifact_is_downloaded_if_the_model_download_fails():
    # e.g. the duplicated model files of the older runs deleted from the files server
    task = _source_task(
        output_models={"model_1000": _model("m1000", "https://files/rl/models/x.pt")}
    )
    task.models["output"]["model_1000"].get_local_copy.return_value = None

    assert ClearMLCheckpoints(task).get_local_copy("model_1000") == Path(
        "/cache/rl/model_1000.pt"
    )


def test_missing_checkpoint_raises():
    checkpoints = ClearMLCheckpoints(_current_task())

    with pytest.raises(FileNotFoundError, match="model_7"):
        checkpoints.get_local_copy("model_7")
    with pytest.raises(FileNotFoundError, match="model_7"):
        checkpoints.get_input_model("model_7")


def test_checkpoint_model_is_the_task_output_model(monkeypatch):
    input_model = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.InputModel", input_model)

    model = ClearMLCheckpoints(_current_task()).get_input_model("model_1000")

    input_model.assert_called_once_with(model_id="m1000")
    assert model is input_model.return_value
    input_model.import_model.assert_not_called()


def test_checkpoint_model_of_an_older_run_is_its_imported_artifact(import_model):
    for task in (_source_task(), _task_with_local_models()):
        import_model.reset_mock()

        ClearMLCheckpoints(task).get_input_model("model_1000")

        import_model.assert_called_once_with(
            weights_url="https://files/rl/model_1000.pt", framework="PyTorch"
        )


def _patch_model(monkeypatch, url: str, task_id: str | None) -> None:
    monkeypatch.setattr(
        utils, "Model", lambda model_id: MagicMock(url=url, task=task_id)
    )


def test_local_model_weights_are_taken_from_the_source_task(monkeypatch, tmp_path):
    task = _local_model_task(
        tmp_path, artifacts={"model_100": _artifact("https://files/rl/model_100.pt")}
    )
    _patch_model(monkeypatch, task.models["output"]["model_100"].url, "rl_task_id")
    monkeypatch.setattr(utils.Task, "get_task", lambda task_id: task)

    assert utils.get_clearml_model_weights("m100") == Path("/cache/rl/model_100.pt")


@pytest.mark.parametrize("task_id", [None, "rl_task_id"])
def test_local_model_weights_outside_of_the_source_task_are_the_local_file(
    monkeypatch, tmp_path, task_id
):
    # e.g. the model of a renamed task entry, its task has no such checkpoint
    weights = tmp_path / "model_100.pt"
    weights.touch()
    _patch_model(monkeypatch, f"file://{weights}", task_id)
    monkeypatch.setattr(
        utils.Task, "get_task", lambda task_id: _source_task(artifacts={})
    )

    assert utils.get_clearml_model_weights("m100") == weights

    weights.unlink()
    with pytest.raises(FileNotFoundError, match="model_100"):
        utils.get_clearml_model_weights("m100")


@pytest.fixture
def import_model(monkeypatch) -> MagicMock:
    """`InputModel.import_model()`, returning a draft model of an earlier anonymous import."""
    model = MagicMock(published=False, tags=["earlier"])
    model.name = "PUSH_T_TRAIN_rl / model_1000"
    import_model = MagicMock(return_value=model)
    monkeypatch.setattr(f"{_MODULE}.InputModel.import_model", import_model)
    return import_model


def test_checkpoint_artifact_is_imported_linked_to_its_task(import_model):
    model = import_checkpoint_artifact(_source_task(), "model_1000")

    import_model.assert_called_once_with(
        weights_url="https://files/rl/model_1000.pt", framework="PyTorch"
    )
    update = model._get_base_model().update.call_args.kwargs
    assert update["name"] == "PUSH_T_TRAIN_rl / model_1000"
    assert (update["task_id"], update["project_id"]) == ("rl_task_id", "rl_project_id")
    assert "https://clearml/rl_task_id/output/log" in update["comment"]
    assert update["tags"] == ["earlier", "checkpoint", "source_task:rl_task_id"]
    metadata = model.set_all_metadata.call_args.args[0]
    assert {k: v["value"] for k, v in metadata.items()} == {
        "source_task_id": "rl_task_id",
        "source_task_name": "PUSH_T_TRAIN_rl",
        "artifact": "model_1000",
        "iteration": "1000",
    }


def test_published_checkpoint_model_is_not_edited(import_model):
    import_model.return_value.published = True

    model = import_checkpoint_artifact(_source_task(), "model_1000")

    model._get_base_model().update.assert_not_called()
    model.set_all_metadata.assert_not_called()


def test_latest_checkpoint_of_the_task_is_connected(monkeypatch, import_model):
    current_task = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.Task.current_task", lambda: current_task)
    monkeypatch.setattr(f"{_MODULE}.Task.get_task", lambda task_id: _source_task())

    model = connect_checkpoint_input_model(
        name="rl_teacher", clearml_task_id="rl_task_id"
    )

    assert import_model.call_args.kwargs["weights_url"].endswith("model_1000.pt")
    model.connect.assert_called_once_with(
        task=current_task, name="rl_teacher", ignore_remote_overrides=True
    )


def test_latest_checkpoint_model_of_the_task_is_connected(monkeypatch):
    current_task = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.Task.current_task", lambda: current_task)
    monkeypatch.setattr(f"{_MODULE}.Task.get_task", lambda task_id: _current_task())
    input_model = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.InputModel", input_model)

    connect_checkpoint_input_model(name="rl_teacher", clearml_task_id="rl_task_id")

    input_model.assert_called_once_with(model_id="m1000")
    input_model.import_model.assert_not_called()
    input_model.return_value.connect.assert_called_once_with(
        task=current_task, name="rl_teacher", ignore_remote_overrides=True
    )


def test_given_model_is_connected_as_is(monkeypatch):
    current_task = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.Task.current_task", lambda: current_task)
    input_model = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.InputModel", input_model)

    # the model takes precedence over the task, as in `resolve_checkpoint()`
    connect_checkpoint_input_model(
        name="rl_teacher", clearml_task_id="rl_task_id", clearml_model_id="model_id"
    )

    input_model.assert_called_once_with(model_id="model_id")
    input_model.return_value.connect.assert_called_once()


def test_nothing_is_connected_without_a_clearml_checkpoint_or_task(monkeypatch):
    monkeypatch.setattr(f"{_MODULE}.Task.current_task", lambda: MagicMock())
    assert connect_checkpoint_input_model(name="rl_teacher") is None

    monkeypatch.setattr(f"{_MODULE}.Task.current_task", lambda: None)
    assert (
        connect_checkpoint_input_model(name="rl_teacher", clearml_task_id="x") is None
    )


def test_connection_failure_is_only_logged(monkeypatch):
    monkeypatch.setattr(f"{_MODULE}.Task.current_task", lambda: MagicMock())
    monkeypatch.setattr(
        f"{_MODULE}.InputModel", MagicMock(side_effect=ValueError("no such model"))
    )

    assert connect_checkpoint_input_model(name="x", clearml_model_id="bad") is None


def _restore_weights_file(path: str) -> None:
    """ClearML's `torch.load()` binding, with the model registration mocked out."""
    WeightsFileHandler.restore_weights_file(
        model=None, filepath=path, framework="PyTorch", task=MagicMock()
    )


def test_load_binding_is_suspended_within_the_context(monkeypatch, tmp_path):
    binding_import = MagicMock()
    monkeypatch.setattr(
        "clearml.binding.frameworks.InputModel.import_model", binding_import
    )
    monkeypatch.setattr(
        f"{_MODULE}.connect_checkpoint_input_model", lambda **kwargs: MagicMock()
    )
    callbacks = dict(WeightsFileHandler._model_pre_callbacks)

    with checkpoint_input_model(name="rl_teacher", clearml_task_id="rl_task_id"):
        _restore_weights_file(str(tmp_path / "model_1000.pt"))
    binding_import.assert_not_called()
    assert WeightsFileHandler._model_pre_callbacks == callbacks

    with without_clearml_load_binding():
        _restore_weights_file(str(tmp_path / "model_1000.pt"))
    binding_import.assert_not_called()


def test_load_binding_is_kept_if_nothing_was_connected(monkeypatch):
    monkeypatch.setattr(
        f"{_MODULE}.connect_checkpoint_input_model", lambda **kwargs: None
    )
    callbacks = dict(WeightsFileHandler._model_pre_callbacks)

    with checkpoint_input_model(name="rl_teacher") as model:
        assert model is None
        assert WeightsFileHandler._model_pre_callbacks == callbacks


def test_save_binding_is_kept():
    info = MagicMock()
    save = WeightsFileHandler.CallbackType.save
    assert clearml_models._skip_load_binding(save, info) is info


def test_bc_task_is_linked_to_its_teacher_task():
    task = MagicMock()

    link_teacher_task(task=task, teacher_task_id="rl_task_id")

    task.set_parent.assert_called_once_with("rl_task_id")
    task.add_tags.assert_called_once_with(["rl_teacher:task/rl_task_id"])
