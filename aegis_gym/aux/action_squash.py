import torch as th
import torch.nn.functional as F

ACTION_SQUASH_MODES = ("clip", "softclip")


def softclip(actions: th.Tensor, beta: float) -> th.Tensor:
    """
    A smooth hard clip to [-1, 1] (two softplus knees): ~identity inside, a knee of sharpness `beta`
    at +-1, the bounds approached asymptotically. Unlike the clip, it keeps a gradient beyond the
    bounds; unlike tanh, it keeps the small actions unscaled.
    """
    # = u - softplus(b(u - 1)) / b + softplus(b(-u - 1)) / b, in the form without the cancellation of
    # two large terms on each side (the function is odd)
    positive = (
        1.0
        - F.softplus(beta * (1.0 - actions)) / beta
        + F.softplus(-beta * (actions + 1.0)) / beta
    )
    negative = (
        -1.0
        + F.softplus(beta * (1.0 + actions)) / beta
        - F.softplus(beta * (actions - 1.0)) / beta
    )
    return th.where(actions >= 0.0, positive, negative)


def squash_actions(actions: th.Tensor, mode: str, beta: float) -> th.Tensor:
    """The policy's raw actions to the executed [-1, 1] ones: "clip" or "softclip" (`softclip()`)."""
    if mode == "clip":
        return actions.clamp(-1.0, 1.0)
    if mode == "softclip":
        return softclip(actions, beta)
    raise ValueError(
        f"Unknown action_squash `{mode}`; use one of {ACTION_SQUASH_MODES}."
    )
