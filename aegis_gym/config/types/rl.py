from dataclasses import dataclass
from typing import Literal

from .base_cfg import BaseCfg


@dataclass(slots=True)
class AlgorithmCfg(BaseCfg):
    class_name: str
    learning_rate: float
    num_learning_epochs: int
    num_mini_batches: int
    schedule: str
    value_loss_coef: float
    clip_param: float
    use_clipped_value_loss: bool
    desired_kl: float
    entropy_coef: float
    gamma: float
    lam: float
    max_grad_norm: float
    normalize_advantage_per_mini_batch: bool
    rnd_cfg: dict | None
    symmetry_cfg: dict | None
    # `class_name: "aegis_gym.runners.mvdeepmdp:WorldModelPPO"`: the MVDeepMDP world model's loss weights and
    # optimizer (see the class). None: the other algorithms.
    world_model: dict | None = None
    # `class_name: "aegis_gym.runners.lr_decay:LRDecayPPO"`: `start_iter`, `end_iter` and `final_lr` of the linear
    # decay. None: the other algorithms.
    lr_decay: dict | None = None


@dataclass(slots=True)
class DistributionCfg(BaseCfg):
    """How the actions are sampled around the actor output."""

    # "GaussianDistribution" keeps one standard deviation per action, learned and independent of
    # the state. "HeteroscedasticGaussianDistribution" makes the actor output it as well, so it
    # varies with the state.
    class_name: str
    # Standard deviation at the start of the training, in action units.
    init_std: float
    # "scalar" stores the standard deviation as it is, "log" stores its logarithm, which keeps it
    # positive and makes the updates multiplicative. `init_std` is in action units either way.
    std_type: Literal["scalar", "log"]


@dataclass(slots=True)
class ActorCfg(BaseCfg):
    class_name: str
    hidden_dims: list[int]
    activation: str
    obs_normalization: bool
    distribution_cfg: DistributionCfg
    # The learned readout of a feature-map observation group, for
    # `class_name: "aegis_gym.runners.readout_model:ReadoutModel"`: its `class_name` (e.g.
    # "enc_mem_dec.readouts:AttentionPool") and keyword arguments. None: no readout (rsl_rl models).
    readout_cfg: dict | None = None
    # `class_name: "aegis_gym.runners.mvdeepmdp:FusionReadoutModel"`: the multimodal fusion of the cameras and the
    # 1D groups (`fusion`, `latent_dim`, ...) and the MVDeepMDP world model (`hidden_dims`, `kl_balance`, ...).
    fusion_cfg: dict | None = None
    world_model_cfg: dict | None = None


@dataclass(slots=True)
class CriticCfg(BaseCfg):
    class_name: str
    hidden_dims: list[int]
    activation: str
    obs_normalization: bool


@dataclass(slots=True)
class PolicyCfg(BaseCfg):
    actor: ActorCfg
    critic: CriticCfg
    reset_last_layer_weights: dict
    detach_actor_grad: bool


@dataclass(slots=True)
class RLCfg(BaseCfg):
    class_name: str
    num_steps_per_env: int
    max_iterations: int
    seed: int
    use_cameras: bool
    obs_groups: dict
    save_interval: int
    best_model_skip_iters: int
    experiment_name: str
    run_name: str
    algorithm: AlgorithmCfg
    init_member_classes: dict
    policy: PolicyCfg
