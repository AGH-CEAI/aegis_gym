import torch as th
from torch import nn


class _AddMeanPriorGrad(th.autograd.Function):
    """
    Identity forward; the backward adds the gradient of coef * mean(mean^2 / 2), i.e. that loss term
    is added to whatever loss the forward output ends in (here the PPO loss, inside rsl_rl's update).
    """

    @staticmethod
    def forward(ctx, mean: th.Tensor, coef: float) -> th.Tensor:
        ctx.save_for_backward(mean)
        ctx.coef = coef
        return mean.clone()

    @staticmethod
    def backward(ctx, grad: th.Tensor) -> tuple[th.Tensor, None]:
        (mean,) = ctx.saved_tensors
        return grad + ctx.coef * mean / mean.numel(), None


class ActionMeanPrior:
    """
    The mean part of KL(pi || N(0, 1)) for a Gaussian actor, coef * mean(mu^2 / 2) of the raw
    (pre-squash) action mean, added to the PPO loss without changing rsl_rl: a forward hook on the
    actor's MLP (its output is the Gaussian mean) routes the output through `_AddMeanPriorGrad` when
    the gradient is enabled (the PPO update; the rollouts run in inference mode). `pop_mean_term()`
    gives the average mean(mu^2 / 2) of the hooked calls since the last call, for the logs.
    """

    def __init__(self, mlp: nn.Module, coef: float):
        self.coef = coef
        self._sum = 0.0
        self._count = 0
        self._handle = mlp.register_forward_hook(self._hook)

    def _hook(
        self, _module: nn.Module, _args: tuple, output: th.Tensor
    ) -> th.Tensor | None:
        if not th.is_grad_enabled():
            return None
        self._sum += float(0.5 * output.detach().pow(2).mean())
        self._count += 1
        return _AddMeanPriorGrad.apply(output, self.coef)

    def pop_mean_term(self) -> float:
        value = self._sum / max(self._count, 1)
        self._sum, self._count = 0.0, 0
        return value

    def remove(self) -> None:
        self._handle.remove()
