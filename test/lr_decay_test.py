"""LRDecayPPO: the learning rate the optimizer steps with over the updates."""

import pytest
import torch as th
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

import aegis_gym.config  # noqa: F401
from aegis_gym.runners.lr_decay import LRDecayPPO

ENVS, STEPS = 4, 3
GROUPS = {"actor": ["policy"], "critic": ["policy"]}
DECAY = {"start_iter": 2, "end_iter": 4, "final_lr": 1e-5}


def _obs() -> TensorDict:
    return TensorDict({"policy": th.randn(ENVS, 5)}, batch_size=[ENVS])


def _ppo(schedule: str = "fixed") -> LRDecayPPO:
    dist = {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
    }
    return LRDecayPPO(
        MLPModel(_obs(), GROUPS, "actor", 2, hidden_dims=[8], distribution_cfg=dist),
        MLPModel(_obs(), GROUPS, "critic", 1, hidden_dims=[8]),
        RolloutStorage("rl", ENVS, STEPS, _obs(), [2], "cpu"),
        num_mini_batches=1,
        num_learning_epochs=1,
        learning_rate=1e-4,
        schedule=schedule,
        lr_decay=DECAY,
    )


def test_learning_rate_is_constant_then_linear_then_final():
    ppo = _ppo()
    used = []
    for _ in range(6):
        for _ in range(STEPS):
            ppo.act(_obs())
            ppo.process_env_step(
                _obs(), th.zeros(ENVS), th.zeros(ENVS, dtype=th.long), {}
            )
        ppo.compute_returns(_obs())
        ppo.update()
        used.append(ppo.optimizer.param_groups[0]["lr"])
        assert ppo.learning_rate == used[-1]
    assert used == pytest.approx([1e-4, 1e-4, 1e-4, 5.5e-5, 1e-5, 1e-5])


def test_needs_the_fixed_schedule():
    with pytest.raises(ValueError, match="fixed"):
        _ppo("adaptive")
