import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch as th
import yaml
from rsl_rl.models import MLPModel
from rsl_rl.utils import LogWriter, resolve_callable
from tensordict import TensorDict

import train
from aegis_gym.aux.logging import clearml_writer
from aegis_gym.aux.logging.clearml_writer import (
    ClearMLLogWriter,
    ensure_output_destination,
)
from aegis_gym.config.types import Algorithm, Control
from aegis_gym.runners import bc_runner, on_policy_runner
from aegis_gym.runners.on_policy_runner import _detach_inputs, _reinit_last_linear
from aegis_gym.runners.writer_cfg import CLEARML_WRITER

CONFIG_DIR = Path(__file__).parent.parent / "aegis_gym/config"


def _rl_section(path):
    data = yaml.safe_load((CONFIG_DIR / path).read_text())
    return data.get("rl", data)


RL_CONFIGS = [
    "defaults/rl.yaml",
    "presets/push_t.yaml",
    "presets/reacher.yaml",
    "presets/peg_in_hole.yaml",
]


@pytest.mark.parametrize("config", RL_CONFIGS)
@pytest.mark.parametrize("model", ["actor", "critic"])
def test_model_class_name_in_config_resolves(config, model):
    resolved = resolve_callable(_rl_section(config)["policy"][model]["class_name"])
    assert issubclass(resolved, MLPModel)


@pytest.mark.parametrize("config", RL_CONFIGS)
def test_obs_groups_use_the_actor_set(config):
    obs_groups = _rl_section(config)["obs_groups"]
    assert "actor" in obs_groups
    assert "policy" not in obs_groups


def test_clearml_writer_class_name_resolves():
    assert resolve_callable(CLEARML_WRITER) is ClearMLLogWriter


def test_clearml_writer_implements_the_log_writer_interface():
    assert issubclass(ClearMLLogWriter, LogWriter)
    assert not getattr(ClearMLLogWriter, "__abstractmethods__", set())


def test_clearml_writer_drops_the_time_scalars():
    source = inspect.getsource(ClearMLLogWriter.add_scalar)
    assert '"/time"' in source


def _make_model(**kwargs) -> MLPModel:
    obs = TensorDict({"policy": th.zeros(2, 4)}, batch_size=[2])
    return MLPModel(
        obs,
        {"actor": ["policy"], "critic": ["policy"]},
        "actor",
        3,
        hidden_dims=[8, 8],
        **kwargs,
    )


@pytest.mark.parametrize("detach", [True, False])
def test_detach_hook_cuts_the_gradient_to_the_observations(detach):
    model = _make_model()
    if detach:
        model.mlp.register_forward_pre_hook(_detach_inputs)
    obs = TensorDict({"policy": th.zeros(2, 4, requires_grad=True)}, batch_size=[2])

    model(obs).sum().backward()

    reached_obs = obs["policy"].grad is not None
    assert reached_obs is not detach


def test_reset_only_touches_the_last_layer():
    model = _make_model()
    linears = [m for m in model.mlp if isinstance(m, th.nn.Linear)]
    first_before = linears[0].weight.clone()
    last_before = linears[-1].weight.clone()
    linears[-1].bias.data.fill_(0.5)

    _reinit_last_linear(model)

    assert th.equal(linears[0].weight, first_before), "an earlier layer was reset"
    assert not th.equal(linears[-1].weight, last_before), "the last layer was not reset"
    assert not linears[-1].bias.any(), "the last layer's bias was not zeroed"


def test_clearml_writer_stop_keeps_the_task_and_the_writer_open():
    source = inspect.getsource(ClearMLLogWriter.stop)
    assert "close()" not in source
    assert "flush()" in source


def test_clearml_writer_task_binds_no_pytorch_checkpoints(monkeypatch, tmp_path):
    task = SimpleNamespace(output_uri=None)
    init = MagicMock(return_value=task)
    monkeypatch.setattr(clearml_writer.Task, "current_task", lambda: None)
    monkeypatch.setattr(clearml_writer.Task, "init", init)

    ClearMLLogWriter(log_dir=str(tmp_path), project_name="PUSH_T")

    frameworks = init.call_args.kwargs["auto_connect_frameworks"]
    assert frameworks == {"tensorboard": False, "pytorch": False}
    assert task.output_uri is True


def test_training_task_binds_no_pytorch_checkpoints(monkeypatch):
    init = MagicMock()
    monkeypatch.setattr(train.Task, "init", init)

    train.init_clearml_task(
        project_name="PUSH_T", algorithm=Algorithm.BC, control=Control.SIM, exp_name="x"
    )

    assert init.call_args.kwargs["auto_connect_frameworks"] == {"pytorch": False}


@pytest.mark.parametrize(
    ("destination", "expected"),
    [(None, True), ("", True), ("s3://bucket/models", "s3://bucket/models")],
)
def test_output_models_are_uploaded_to_the_task_destination(destination, expected):
    task = SimpleNamespace(output_uri=destination)

    ensure_output_destination(task)

    # True: the default destination, see `Task.output_uri`
    assert task.output_uri == expected


def test_checkpoints_are_the_task_output_models_only(monkeypatch):
    output_model = MagicMock(side_effect=lambda **kwargs: MagicMock(init=kwargs))
    monkeypatch.setattr(clearml_writer, "OutputModel", output_model)
    writer = object.__new__(ClearMLLogWriter)
    writer.task = MagicMock()
    writer.task.name = "PUSH_T_rl"
    writer._checkpoint_models = {}

    writer.save_model("/tmp/logs/model_100.pt", it=100)
    writer.save_model("/tmp/logs/model_best.pt", it=90)
    writer.save_model("/tmp/logs/model_best.pt", it=140)

    writer.task.upload_artifact.assert_not_called()
    created = [call.kwargs for call in output_model.call_args_list]
    assert [kwargs["name"] for kwargs in created] == [
        "PUSH_T_rl / model_100",
        "PUSH_T_rl / model_best",
    ]
    assert all(kwargs["task"] is writer.task for kwargs in created)
    best = writer._checkpoint_models["model_best"].update_weights.call_args_list
    assert [call.kwargs["iteration"] for call in best] == [90, 140]
    for call in best:
        assert call.kwargs["weights_filename"] == "/tmp/logs/model_best.pt"
        # the resume and the evaluation load the local file
        assert call.kwargs["auto_delete_file"] is False
        # uploaded before the next save overwrites the file
        assert call.kwargs["async_enable"] is False
    (model_100,) = writer._checkpoint_models["model_100"].update_weights.call_args_list
    assert model_100.kwargs["async_enable"] is True


def test_failed_checkpoint_upload_is_only_logged(monkeypatch):
    model = MagicMock(**{"update_weights.side_effect": ValueError("files server down")})
    monkeypatch.setattr(clearml_writer, "OutputModel", MagicMock(return_value=model))
    writer = object.__new__(ClearMLLogWriter)
    writer.task = MagicMock()
    writer._checkpoint_models = {}

    writer.save_model("/tmp/logs/model_best.pt", it=90)


def test_unavailable_output_destination_is_only_logged():
    class _Task:
        output_uri = None

        def __setattr__(self, name, value):
            raise ValueError("Could not get access credentials")

    ensure_output_destination(_Task())


def _writer_with_fake_task(log_cfg_as_hyperparams: bool):
    writer = object.__new__(ClearMLLogWriter)
    writer._log_cfg_as_hyperparams = log_cfg_as_hyperparams
    connected: dict[str, object] = {}
    writer.task = SimpleNamespace(
        connect=lambda cfg, name: connected.__setitem__(name, cfg)
    )
    return writer, connected


TRAIN_CFG = {
    "num_steps_per_env": 24,
    "actor": {"hidden_dims": [8]},
    "critic": {"hidden_dims": [8]},
    "algorithm": {"gamma": 0.99},
}


def test_store_config_connects_every_section():
    writer, connected = _writer_with_fake_task(log_cfg_as_hyperparams=True)

    writer.store_config({"num_envs": 4}, TRAIN_CFG)

    assert set(connected) == {
        "runner_cfg",
        "actor_cfg",
        "critic_cfg",
        "alg_cfg",
        "env_cfg",
    }
    assert connected["actor_cfg"] == {"hidden_dims": [8]}
    assert connected["alg_cfg"] == {"gamma": 0.99}
    assert set(connected["runner_cfg"]) == {"num_steps_per_env"}


def test_store_config_honours_the_disable_flag():
    writer, connected = _writer_with_fake_task(log_cfg_as_hyperparams=False)

    writer.store_config({"num_envs": 4}, TRAIN_CFG)

    assert connected == {}


def test_both_runners_translate_the_logger_config():
    for module in (on_policy_runner, bc_runner):
        source = inspect.getsource(module)
        assert "resolve_log_writer_cfg(" in source, module.__name__


def test_behavior_cloning_initializes_the_logging_writer():
    source = inspect.getsource(bc_runner.BehaviorCloningRunner.__init__)
    assert "init_logging_writer()" in source
