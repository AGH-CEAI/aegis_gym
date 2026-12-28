from dataclasses import dataclass, field
from typing import Literal

from .base_cfg import BaseCfg
from .rl import AlgorithmCfg


@dataclass(slots=True)
class CNNLayerCfg(BaseCfg):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int


@dataclass(slots=True)
class VisionEncoderCfg(BaseCfg):
    conv_layers: list[CNNLayerCfg]
    # the normalization after each convolution: "batch" (BatchNorm2d, running statistics of the training
    # images) or "group" (GroupNorm with `norm_groups` groups, per image: no statistics carried to the
    # deployment, 1 group = Bartyzel RA-L 2024's image encoder)
    norm: Literal["batch", "group"] = "batch"
    norm_groups: int = 1


@dataclass(slots=True)
class FusionCfg(BaseCfg):
    fusion_output_dim: int | None = None
    pool_size: int | None = None
    num_heads: int | None = None


@dataclass(slots=True)
class MemoryCfg(BaseCfg):
    # the enc_mem_dec memory between the fused image features (+ state_obs) and the action head:
    # "none" (memoryless, needs no enc_mem_dec), "frame_stack", "gru", "lstm", "attention_window",
    # "hopfield";
    # "identity": memoryless too, but trained on the chunks as the memories (their control)
    type: str = "none"
    # the current step's features appended to the memory's output
    residual: bool = False
    hidden_dim: int = 256  # gru, lstm
    num_layers: int = 1  # gru, lstm
    num_frames: int = 4  # frame_stack
    frame_stride: int = 1  # frame_stack: the steps between the stacked frames
    window: int = (
        16  # attention_window, hopfield: the steps attended, the current one included
    )
    model_dim: int = 128  # attention_window, hopfield
    num_heads: int = 4  # attention_window
    update_steps: int = 1  # hopfield: the retrieval iterations
    # trained on chunks of the buffer: `burn_in` steps warm the state up (no gradients), the loss
    # is on the next `sequence_length` steps
    sequence_length: int = 32
    burn_in: int = 16


@dataclass(slots=True)
class LatentPredictorCfg(BaseCfg):
    # a small latent world model between the student's features and the action head: from the features' history
    # and the last executed actions it predicts the features of the clean image (without the image
    # augmentation: camera freezes, distractors, ...). Needs the "identity" memory (the chunks of steps in time
    # order); starts as the plain student, also from its checkpoint (`--resume`)
    enabled: bool = False
    action_history: int = 3  # the executed actions before the current step
    hidden_dim: int = 384
    loss_weight: float = 1.0  # of the clean features' loss


@dataclass(slots=True)
class DynamicsCfg(BaseCfg):
    # the latent world model of MVDeepMDP (Bartyzel, RA-L 2024) on the multimodal experts: per expert and
    # for the joint latent a Gaussian transition p(z_t+1 | z_t, a_t) (the executed action) and a reward
    # decoder, trained on the memory's chunks; needs poe / gpoe, a memory and enc_mem_dec's `dynamics`
    enabled: bool = False
    kl_weight: float = 1.0  # beta of the dynamics KL (J_DYN)
    reward_weight: float = (
        1.0  # of the reward decoders' NLL (J_REW); 0: no reward decoders
    )
    hidden_dims: list[int] = field(default_factory=lambda: [512, 512])
    # the encoders trained only by the world model (the paper's stopped policy gradient): the action
    # head and the latent pose decoder get the features detached
    detach_policy: bool = False
    # the joint transition's prediction of this step, p(z_t | z_t-1, a_t-1), as one more gPoE expert
    # ("dynamics"; a recurrent belief, a memory as an expert); missing at an episode start
    prior_expert: bool = False
    # in training, the prior expert left out per chunk with this probability (the gate must also work
    # without the memory; against the posterior collapsing onto the prior)
    prior_dropout: float = 0.5
    # each dynamics KL balanced as in DreamerV3: this share of its gradient trains the transition
    # towards the (stopped) posterior, the rest the posterior towards the (stopped) transition;
    # None: the paper's plain KL (against the representation collapse: e.g. 0.8)
    kl_balance: float | None = None
    # each dynamics KL clipped from below at this many nats (no gradient below it); 0: none
    free_nats: float = 0.0
    # what the prior expert predicts from: "sample" (the last step's joint latent, the joint transition of
    # the world model) or "moments" (the last step's joint mean and log variance, its own transition
    # trained with the KL to the next observation posterior - a filter carrying its uncertainty)
    prior_input: str = "sample"
    # the transitions and reward decoders get the last this many executed actions, not only a_t (the
    # admittance and the arm lag behind the actions); above 1 not with the `prior_expert`
    action_history: int = 1


@dataclass(slots=True)
class MultimodalCfg(BaseCfg):
    # the enc_mem_dec multimodal fusion in place of the vision encoder + fusion + the concatenated
    # `state_obs`: each camera and each `state_obs` entry gets its own encoder, then "concat" (their
    # features), "poe" (Gaussian experts, their product) or "gpoe" (the generalized product, Bartyzel
    # RA-L 2024); "none": the vision path above (needs no enc_mem_dec)
    fusion: str = "none"
    feature_dim: int = 128  # each modality encoder's output
    latent_dim: int = 128  # poe, gpoe: the experts' and the joint latent
    # the camera's CNN is the `vision_encoder` (`vision_encoder_spatial` with attention_spatial)
    image_pooling: str = "attention"  # attention, spatial_softmax
    state_hidden_dims: list[int] = field(default_factory=lambda: [512, 512])
    gate_hidden_dim: int = 256  # gpoe
    prior_expert: bool = False  # poe, gpoe: N(0, I) as one more expert
    # poe, gpoe: the latent is a sample of the joint in the training step (the mean when acting)
    sample: bool = True
    # poe, gpoe: the weight of the experts' KL to N(0, I) in the BC loss
    kl_weight: float = 0.0
    # in the training step: each modality left out (its expert out of the product, its features zeroed)
    # with this probability, per sample (per chunk with a memory); at least one stays; needs the
    # enc_mem_dec presence mask
    modality_dropout: float = 0.0
    # the fusion's names that may drop (camera_<i>, the state_obs entries); empty: all
    modality_dropout_names: list[str] = field(default_factory=list)
    # per-modality probabilities in place of `modality_dropout` for the listed names (same order as the
    # probabilities), e.g. a state input the student should not lean on dropped more often
    modality_dropout_override_names: list[str] = field(default_factory=list)
    modality_dropout_override_probs: list[float] = field(default_factory=list)
    dynamics: DynamicsCfg = field(default_factory=DynamicsCfg)


@dataclass(slots=True)
class PolicyBCCfg(BaseCfg):
    encoder_type: str
    fusion_type: str
    use_pose_head: bool
    vision_encoder: VisionEncoderCfg
    vision_encoder_spatial: VisionEncoderCfg
    linear_fusion: FusionCfg
    attention_vector_fusion: FusionCfg
    attention_spatial_fusion: FusionCfg
    # None: taken from `state_obs`; a number is checked against it
    action_head_state_obs_dim: int | None
    action_head_hidden_dims: list[int]
    pose_head_hidden_dims: list[int]
    # the student's non-image inputs, the env's state terms concatenated in this order (see
    # `BaseEnv.get_state_obs()`); empty for an image-only student
    state_obs: list[str] = field(default_factory=lambda: ["tcp_pose"])
    # the student's cameras, of the env's `IMAGE_MODALITIES` in their order (e.g. ["cam_scene"]); empty: all of them
    cameras: list[str] = field(default_factory=list)
    memory: MemoryCfg = field(default_factory=MemoryCfg)
    latent_predictor: LatentPredictorCfg = field(default_factory=LatentPredictorCfg)
    # a decoder of the tee's planar pose (x, y in dm, sin / cos yaw) from the action head's input (the
    # memory's output, the features without a memory), its loss weighted by this (0: no decoder)
    latent_pose_loss_weight: float = 0.0
    latent_pose_hidden_dims: list[int] = field(default_factory=lambda: [128])
    # the decoder's frame: "world" (absolute) or "goal" (the tee relative to the episode's goal)
    latent_pose_frame: str = "world"
    # the decoder as a Gaussian: a mean and a log variance per output, trained with the Gaussian NLL (its
    # confidence in the tee pose) instead of the MSE; the mean is the decoded pose
    latent_pose_variational: bool = False
    # per-expert tee pose decoders (multimodal): a small MLP per listed modality expert decodes the tee pose from
    # that expert's mean alone, its MSE weighted by this (0: none) - forces e.g. the tool cameras to encode the tee
    expert_pose_loss_weight: float = 0.0
    expert_pose_modalities: list[str] = field(
        default_factory=lambda: ["camera_0", "camera_1", "camera_2"]
    )
    expert_pose_hidden_dims: list[int] = field(default_factory=lambda: [64])
    # a binary head predicting the robot's contact with the tee (the env's privileged `tee_contact`)
    # from the action head's input, its BCE loss weighted by this (0: no head)
    contact_loss_weight: float = 0.0
    contact_hidden_dims: list[int] = field(default_factory=lambda: [128])
    # the student's own action change between consecutive steps, E||a_t - a_t-1||^2 within the memory chunks
    # (episode starts excluded), weighted into the BC loss (0: logged only) - against chattering actions;
    # needs a memory (identity included) for the steps in time order
    action_rate_loss_weight: float = 0.0
    # H-gPoE-T: KL(student joint || teacher joint) of the multimodal (poe / gpoe) latent to the latent of a
    # (g)PoE teacher (`runners/gpoe_actor.py`, the same `latent_dim`), weighted into the loss (0: off);
    # without a memory (the shuffled steps)
    latent_distill_weight: float = 0.0
    multimodal: MultimodalCfg = field(default_factory=MultimodalCfg)


@dataclass(slots=True)
class BCCfg(BaseCfg):
    algorithm: AlgorithmCfg
    best_model_skip_iters: int
    buffer_size: int
    eval_freq: int
    learning_rate: float
    max_grad_norm: float
    num_epochs: int
    num_mini_batches: int
    num_steps_per_env: int
    reset_last_layer_weights_interval: int
    reset_last_layer_weights_part: Literal["actor", "critic", "both"]
    save_freq: int
    save_recon_freq: int
    save_recons: bool
    use_teacher_mixing: bool
    use_cameras: bool
    policy: PolicyBCCfg
    # train on the teacher actions clipped to the env's [-1, 1], i.e. on what is executed
    clip_teacher_actions: bool = False
    # "uint8" stores the [0, 1] images in 1/255 steps, a quarter of the float32 memory
    image_buffer_dtype: str = "float32"
    # Learning-rate schedule across training iterations: "constant" or "cosine" (decaying to `min_learning_rate`)
    lr_schedule: Literal["constant", "cosine"] = "constant"
    min_learning_rate: float = 0.0
    # Exponential moving average decay for student weights (0.0 = disabled; e.g. 0.999)
    ema_decay: float = 0.0
