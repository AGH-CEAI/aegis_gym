import math
from types import SimpleNamespace

import pytest
import torch as th
from bc_multimodal_test import _training_runner

from aegis_gym.runners.bc_policy import ExperienceBuffer, gaussian_kl_diag

pytest.importorskip("enc_mem_dec.multimodal")

LATENT_DIM = 6  # the students' of `_training_runner()`


class _GPoETeacher:
    """A (g)PoE teacher stand-in: actions and the joint latent of the observation."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        self.gpoe_cfg = SimpleNamespace(latent_dim=latent_dim)

    def __call__(self, obs: th.Tensor) -> th.Tensor:
        return obs[:, :2].tanh()

    def latent_distribution(self, obs: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        mean = obs[:, : self.gpoe_cfg.latent_dim]
        return mean, th.full_like(mean, -1.0)


def _distilling_runner(tmp_path, teacher=None, fusion="gpoe", weight=1.0, memory=None):
    runner = _training_runner(tmp_path, fusion, 0.0, memory or {"type": "none"})
    runner._teacher = teacher or _GPoETeacher()
    runner.cfg_train.policy.latent_distill_weight = weight
    runner._latent_distill_dim = runner._resolve_latent_distill()
    runner._buffer = ExperienceBuffer(
        num_envs=runner.env.num_envs,
        max_size=runner.cfg_train.buffer_size,
        img_shape=(9, 16, 16),
        state_dim=9,
        action_dim=2,
        dtype=th.float32,
        image_dtype=th.uint8,
        teacher_latent_dim=runner._latent_distill_dim,
    )
    return runner


def test_gaussian_kl_diag_matches_torch():
    q_mean, q_log_var = th.randn(5, 4), th.randn(5, 4)
    p_mean, p_log_var = th.randn(5, 4), th.randn(5, 4)
    expected = th.distributions.kl_divergence(
        th.distributions.Normal(q_mean, (0.5 * q_log_var).exp()),
        th.distributions.Normal(p_mean, (0.5 * p_log_var).exp()),
    ).sum(-1)
    th.testing.assert_close(
        gaussian_kl_diag(q_mean, q_log_var, p_mean, p_log_var), expected
    )
    th.testing.assert_close(
        gaussian_kl_diag(q_mean, q_log_var, q_mean, q_log_var), th.zeros(5)
    )


def test_buffer_stores_the_teacher_latents():
    buffer = ExperienceBuffer(
        num_envs=2,
        max_size=3,
        img_shape=(3, 4, 4),
        state_dim=1,
        action_dim=2,
        teacher_latent_dim=4,
    )
    latents = th.randn(3, 2, 8)
    for step_latents in latents:  # a full buffer: the batch holds every step
        buffer.add(
            th.rand(2, 3, 4, 4),
            th.rand(2, 1),
            th.rand(2, 7),
            th.rand(2, 2),
            teacher_latents=step_latents,
        )
    (batch,) = buffer.get_batches(num_mini_batches=1, num_epochs=1)
    th.testing.assert_close(
        batch["teacher_latents"].sort(dim=0).values,
        latents.flatten(0, 1).sort(dim=0).values,
    )
    with pytest.raises(ValueError):
        buffer.add(th.rand(2, 3, 4, 4), th.rand(2, 1), th.rand(2, 7), th.rand(2, 2))


def test_buffer_without_the_teacher_latents_by_default():
    buffer = ExperienceBuffer(
        num_envs=2, max_size=3, img_shape=(3, 4, 4), state_dim=1, action_dim=2
    )
    buffer.add(th.rand(2, 3, 4, 4), th.rand(2, 1), th.rand(2, 7), th.rand(2, 2))
    (batch,) = buffer.get_batches(num_mini_batches=1, num_epochs=1)
    assert "teacher_latents" not in batch


def test_buffer_memory_estimate_counts_the_teacher_latents():
    args = {
        "num_envs": 2,
        "max_size": 3,
        "img_shape": (3, 4, 4),
        "state_dim": 1,
        "action_dim": 2,
        "dtype": th.float32,
        "image_dtype": th.float32,
    }
    base = ExperienceBuffer.estimate_bytes(**args)
    assert (
        ExperienceBuffer.estimate_bytes(**args, teacher_latent_dim=4)
        == base + 6 * 8 * 4
    )


def test_training_distills_the_teacher_latent(tmp_path):
    runner = _distilling_runner(tmp_path)
    assert runner._latent_distill_dim == LATENT_DIM
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}
    runner.learn(num_learning_iterations=4)
    kls = runner.logger.scalars["BC/latent_distill_kl"]
    assert len(kls) == 4 and all(math.isfinite(v) and v > 0 for v in kls)
    after = runner._policy.state_dict()
    assert any(
        not th.equal(before[k], after[k])
        for k in before
        if k.startswith("multimodal.heads.")
    )


def test_distillation_is_off_by_default(tmp_path):
    runner = _distilling_runner(tmp_path, weight=0.0)
    assert runner._latent_distill_dim == 0
    runner.learn(num_learning_iterations=1)
    assert "BC/latent_distill_kl" not in runner.logger.scalars


@pytest.mark.parametrize(
    "kwargs",
    [
        {"teacher": SimpleNamespace()},  # an MLP teacher: no latent
        {"teacher": _GPoETeacher(latent_dim=LATENT_DIM + 1)},
        {"fusion": "concat"},
        {"memory": {"type": "identity", "sequence_length": 4, "burn_in": 4}},
    ],
    ids=["mlp_teacher", "latent_dim", "concat", "memory"],
)
def test_distillation_config_errors(tmp_path, kwargs):
    with pytest.raises(ValueError):
        _distilling_runner(tmp_path, **kwargs)
