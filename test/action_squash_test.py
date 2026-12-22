import pytest
import torch as th
from torch import nn

from aegis_gym.aux.action_squash import softclip, squash_actions
from aegis_gym.envs.push_t_env import PushTEnv
from aegis_gym.runners.kl_prior import ActionMeanPrior


def test_softclip_is_near_identity_inside_and_bounded_outside():
    u = th.tensor([-0.5, 0.0, 0.3, 0.5])
    assert th.allclose(softclip(u, 10.0), u, atol=2e-3)
    big = th.tensor([-50.0, -3.0, 3.0, 50.0])
    out = softclip(big, 5.0)
    assert (out.abs() <= 1.0 + 1e-6).all()
    assert out[0].item() == pytest.approx(-1.0, abs=1e-4)
    assert out[-1].item() == pytest.approx(1.0, abs=1e-4)
    assert softclip(th.tensor(0.0), 5.0).item() == pytest.approx(0.0, abs=1e-6)


def test_softclip_is_monotonic_odd_and_differentiable():
    u = th.linspace(-4.0, 4.0, 401, requires_grad=True)
    out = softclip(u, 5.0)
    # strictly increasing where float32 resolves it, never decreasing
    assert (out[1:] - out[:-1] >= 0).all()
    inner = slice(100, 301)  # u in [-2, 2]
    assert (out[inner][1:] - out[inner][:-1] > 0).all()
    assert th.allclose(out, -softclip(-u, 5.0), atol=1e-6)
    out.sum().backward()
    assert (
        th.isfinite(u.grad).all() and (u.grad >= 0).all() and (u.grad[inner] > 0).all()
    )
    # ~1 in the middle, the knees soften it towards the bounds
    assert u.grad[200].item() == pytest.approx(1.0, abs=0.02)


def test_softclip_matches_the_softplus_definition():
    u = th.linspace(-3.0, 3.0, 61, dtype=th.float64)
    beta = 5.0
    direct = (
        u
        - th.nn.functional.softplus(beta * (u - 1.0)) / beta
        + th.nn.functional.softplus(beta * (-u - 1.0)) / beta
    )
    assert th.allclose(softclip(u, beta), direct, atol=1e-12)


def test_squash_actions_modes():
    u = th.tensor([-2.0, 0.2, 3.0])
    assert th.equal(squash_actions(u, "clip", 5.0), u.clamp(-1.0, 1.0))
    assert th.equal(squash_actions(u, "softclip", 5.0), softclip(u, 5.0))
    with pytest.raises(ValueError, match="action_squash"):
        squash_actions(u, "tanh", 5.0)


def test_push_t_defaults_keep_the_clip():
    defaults = PushTEnv.get_default_env_specific_dict()
    assert defaults["action_squash"] == "clip"
    assert defaults["action_squash_beta"] == 5.0


def test_action_mean_prior_adds_the_mean_kl_gradient():
    th.manual_seed(0)
    mlp = nn.Linear(3, 2)
    x = th.randn(8, 3)
    coef = 0.3

    ref = nn.Linear(3, 2)
    ref.load_state_dict(mlp.state_dict())
    mu_ref = ref(x)
    (mu_ref.sum() + coef * (0.5 * mu_ref.pow(2)).mean()).backward()

    prior = ActionMeanPrior(mlp, coef)
    mu = mlp(x)
    mu.sum().backward()

    assert th.allclose(mlp.weight.grad, ref.weight.grad, atol=1e-6)
    assert th.allclose(mlp.bias.grad, ref.bias.grad, atol=1e-6)
    assert prior.pop_mean_term() == pytest.approx(
        (0.5 * mu_ref.detach().pow(2)).mean().item()
    )
    assert prior.pop_mean_term() == 0.0


def test_action_mean_prior_leaves_the_rollouts_untouched():
    mlp = nn.Linear(3, 2)
    prior = ActionMeanPrior(mlp, 1.0)
    x = th.randn(4, 3)
    with th.inference_mode():
        out = mlp(x)
    assert th.equal(out, nn.functional.linear(x, mlp.weight, mlp.bias))
    assert prior.pop_mean_term() == 0.0
    prior.remove()
