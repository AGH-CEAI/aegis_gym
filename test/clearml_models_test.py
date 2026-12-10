from collections import OrderedDict
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from clearml.backend_interface.task.models import ModelsList
from clearml.binding.frameworks import WeightsFileHandler

from aegis_gym.aux.utils import checkpoint_prefix, clearml_models
from aegis_gym.aux.utils.clearml_models import (
    checkpoint_input_model,
    connect_checkpoint_input_model,
    get_checkpoint_input_model,
    get_clearml_checkpoint,
    has_clearml_checkpoint,
    import_checkpoint_artifact,
    link_teacher_task,
    list_clearml_checkpoints,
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
    assert list_clearml_checkpoints(task) == [(100, "model_100"), (1000, "model_1000")]
    assert list_clearml_checkpoints(task, prefix="checkpoint") == []


@pytest.mark.parametrize(
    ("algorithm", "file_name"),
    [(Algorithm.RL, "model_1000.pt"), (Algorithm.BC, "checkpoint_1000.pt")],
)
def test_checkpoints_of_each_algorithm_are_listed(algorithm, file_name):
    name = Path(file_name).stem  # the checkpoint file of `OnPolicyRunner` / `BCRunner`
    task = _source_task(
        artifacts={}, output_models={name: _model("m", f"https://files/{file_name}")}
    )

    assert list_clearml_checkpoints(task, checkpoint_prefix(algorithm)) == [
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

    assert list_clearml_checkpoints(task, prefix="checkpoint") == [
        (50, "checkpoint_0050")
    ]
    assert has_clearml_checkpoint(task, "model_best")
    assert not has_clearml_checkpoint(task, "checkpoint_0100")


def test_checkpoints_of_an_older_bc_run_are_named_after_their_files(import_model):
    # the older BC runs named the artifacts `model_<N>`, their models are `checkpoint_<N>`
    task = _source_task(
        artifacts={
            "model_50": _artifact("https://files/bc/model_50/checkpoint_0050.pt"),
            "model_100": _artifact("https://files/bc/model_100/checkpoint_0100.pt"),
            "model_best": _artifact("https://files/bc/model_best/model_best.pt"),
        }
    )

    assert list_clearml_checkpoints(task, checkpoint_prefix(Algorithm.BC)) == [
        (50, "checkpoint_0050"),
        (100, "checkpoint_0100"),
    ]
    assert list_clearml_checkpoints(task, checkpoint_prefix(Algorithm.RL)) == []
    assert has_clearml_checkpoint(task, "model_best")
    assert get_clearml_checkpoint(task, "checkpoint_0100") == Path(
        "/cache/bc/model_100/checkpoint_0100.pt"
    )
    get_checkpoint_input_model(task, "checkpoint_0100")
    assert import_model.call_args.kwargs["weights_url"].endswith("checkpoint_0100.pt")


def test_checkpoint_is_downloaded_from_its_model():
    task = _current_task()

    assert get_clearml_checkpoint(task, "model_1000") == Path("/cache/m1000.pt")


def test_checkpoint_of_an_older_run_is_downloaded_from_its_artifact():
    for task in (_source_task(), _task_with_local_models()):
        assert get_clearml_checkpoint(task, "model_1000") == Path(
            "/cache/rl/model_1000.pt"
        )
        task.models["output"].get(
            "model_1000", MagicMock()
        ).get_local_copy.assert_not_called()


def test_local_model_on_this_machine_is_used(tmp_path):
    weights = tmp_path / "model_100.pt"
    weights.touch()
    model = _model("m100", f"file://{weights}")
    model.get_local_copy.return_value = str(weights)
    task = _source_task(output_models={"model_100": model})

    assert get_clearml_checkpoint(task, "model_100") == weights


def test_artifact_is_downloaded_if_the_model_download_fails():
    # e.g. the duplicated model files of the older runs deleted from the files server
    task = _source_task(
        output_models={"model_1000": _model("m1000", "https://files/rl/models/x.pt")}
    )
    task.models["output"]["model_1000"].get_local_copy.return_value = None

    assert get_clearml_checkpoint(task, "model_1000") == Path("/cache/rl/model_1000.pt")


def test_missing_checkpoint_raises():
    with pytest.raises(FileNotFoundError, match="model_7"):
        get_clearml_checkpoint(_current_task(), "model_7")


def test_checkpoint_model_is_the_task_output_model(monkeypatch):
    input_model = MagicMock()
    monkeypatch.setattr(f"{_MODULE}.InputModel", input_model)

    model = get_checkpoint_input_model(_current_task(), "model_1000")

    input_model.assert_called_once_with(model_id="m1000")
    assert model is input_model.return_value
    input_model.import_model.assert_not_called()


def test_checkpoint_model_of_an_older_run_is_its_imported_artifact(import_model):
    for task in (_source_task(), _task_with_local_models()):
        import_model.reset_mock()

        get_checkpoint_input_model(task, "model_1000")

        import_model.assert_called_once_with(
            weights_url="https://files/rl/model_1000.pt", framework="PyTorch"
        )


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
