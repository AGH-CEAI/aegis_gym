"""
A small latent world model on top of a BC student: from the history of the student's features (of the
images it sees: frozen, covered, ...) and the last executed actions it predicts the features of the clean
image, which the action head then acts on.
"""

from typing import NamedTuple

import torch as th
import torch.nn.functional as F
from torch import nn

from aegis_gym.config.types import LatentPredictorCfg


class PredictorState(NamedTuple):
    """The recurrent state [batch, hidden] and the last executed actions [batch, k, A], the newest first."""

    hidden: th.Tensor
    actions: th.Tensor

    def with_last_action(self, action: th.Tensor) -> "PredictorState":
        """The newest action replaced by the one the env has executed (e.g. the teacher's)."""
        if self.actions.shape[1] == 0:
            return self
        actions = self.actions.clone()
        actions[:, 0] = action
        return self._replace(actions=actions)


def previous_actions(
    executed: th.Tensor, episode_starts: th.Tensor, length: int
) -> th.Tensor:
    """
    [time, batch, length, A] the `length` actions executed before each step of the same episode, the
    newest first; zeros before the episode's (or the chunk's) first step.
    """
    keep = (~episode_starts.bool()).unsqueeze(-1).to(executed.dtype)
    previous, stacked = executed, []
    for _ in range(length):
        previous = th.cat([th.zeros_like(previous[:1]), previous[:-1]]) * keep
        stacked.append(previous)
    if not stacked:
        return executed.new_zeros(*executed.shape[:2], 0, executed.shape[-1])
    return th.stack(stacked, dim=2)


class LatentPredictor(nn.Module):
    """
    `features + correction(features, state_obs, last actions, recurrent state)`, trained towards the
    features of the clean image (`loss()`) and by the student's own losses. The correction starts at zero,
    so a finished student acts as before. The correction's input is detached: the prediction never changes
    the student's encoders, which keep their usual gradients through the features.
    """

    def __init__(
        self,
        cfg: LatentPredictorCfg,
        features_dim: int,
        state_obs_dim: int,
        action_dim: int,
    ):
        super().__init__()
        if cfg.action_history < 0:
            raise ValueError("latent_predictor.action_history needs to be >= 0")
        self.action_history = cfg.action_history
        self.action_dim = action_dim
        input_dim = features_dim + state_obs_dim + cfg.action_history * action_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
        )
        self.rnn = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)
        self.correction = nn.Sequential(
            nn.Linear(2 * cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, features_dim),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def initial_state(self, batch_size: int, device: th.device) -> PredictorState:
        return PredictorState(
            hidden=th.zeros(batch_size, self.rnn.hidden_size, device=device),
            actions=th.zeros(
                batch_size, self.action_history, self.action_dim, device=device
            ),
        )

    @staticmethod
    def reset(state: PredictorState, dones: th.Tensor) -> PredictorState:
        keep = (~dones.bool()).to(state.hidden.dtype)
        return PredictorState(
            hidden=state.hidden * keep.view(-1, 1),
            actions=state.actions * keep.view(-1, 1, 1),
        )

    def step(
        self, features: th.Tensor, state_obs: th.Tensor, state: PredictorState
    ) -> tuple[th.Tensor, PredictorState]:
        """The predicted clean features of one step; the caller pushes the action (`push_action()`)."""
        x = th.cat([features.detach(), state_obs, state.actions.flatten(1)], dim=-1)
        x = self.encoder(x)
        hidden = self.rnn(x, state.hidden)
        predicted = features + self.correction(th.cat([hidden, x], dim=-1))
        return predicted, state._replace(hidden=hidden)

    @staticmethod
    def push_action(state: PredictorState, action: th.Tensor) -> PredictorState:
        """The state for the next step, after the `action` [batch, A] of this one."""
        actions = th.cat([action.unsqueeze(1), state.actions], dim=1)
        return state._replace(actions=actions[:, : state.actions.shape[1]])

    def sequence(
        self,
        features: th.Tensor,
        state_obs: th.Tensor,
        actions: th.Tensor,
        hidden: th.Tensor,
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor]:
        """
        `step()` over chunks [time, batch, ...] with the `previous_actions()` of each step: the predicted
        features and the last recurrent state.
        """
        predicted = []
        for t in range(features.shape[0]):
            state = PredictorState(
                hidden * (~episode_starts[t].bool()).to(hidden.dtype).view(-1, 1),
                actions[t],
            )
            y, state = self.step(features[t], state_obs[t], state)
            hidden = state.hidden
            predicted.append(y)
        return th.stack(predicted), hidden


def clean_latent_loss(
    predicted: th.Tensor, features: th.Tensor, clean: th.Tensor
) -> th.Tensor:
    """
    The smooth L1 between the predicted and the clean image's features, each dim in units of its spread
    over the mini-batch. The student's own `features` under the correction get no gradient from it.
    """
    clean = clean.detach()
    scale = clean.flatten(0, -2).std(dim=0).clamp(min=1e-3)
    predicted = predicted - features + features.detach()
    return F.smooth_l1_loss(predicted / scale, clean / scale)
