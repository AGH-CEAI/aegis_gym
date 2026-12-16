"""Reacher from the scene camera through a frozen visual encoder (VFFE sim-to-real validation).

The actor sees the TCP pose and ``z_t = readout(encoder(o_t))`` of the scene camera; the target pose comes from the
image only. The critic keeps the privileged state of ``ReacherEnv`` (asymmetric actor-critic; the critic is not
needed on the real robot). The same camera model runs in simulation and on the real station (``aegis_ros`` streams
the RGB frame through the gRPC bridge), so the policy is deployed unchanged. The encoder is frozen and runs under
``inference_mode``; ``env_specific_dict["camera_encoder"]`` configures it:

* ``backbone``: torchvision ResNet name (``resnet18``) truncated after ``last_layer`` (``layer2``), ImageNet weights.
* ``readout``: ``spatial_softmax`` (keypoints, ``2C``), ``mean_pool`` (``C``), ``flatten`` (whole map as a vector),
  or ``attention_pool``: the camera side sends the feature map ``(C, h, w)`` as the observation group ``z`` and the
  actor pools it with a learned attention pool (``aegis_gym.runners.readout_model:ReadoutModel``, preset
  ``reacher_vffe_attn``). The attention pool is learned with the policy, so it runs on the agent side, not on the
  camera; in the VFFE experiments it kept the zero-shot robustness that spatial softmax lost.
* ``pca_stats`` / ``pca_dim``: optional fixed channel projection ``C -> d`` before the readout (the camera-side
  compression of the VFFE paper, a 1x1 convolution that also compiles into the OAK-D blob).
* ``precision``: ``fp16`` as on the OAK-D NPU (RVC2), or ``fp32``.
"""

import torch as th
from tensordict import TensorDict

from aegis_gym.config.types import ExpConfig, Modality

from .reacher_env import ReacherEnv
from .registry import register_env
from .scene import BaseScene

DEFAULT_CAMERA_ENCODER = {
    "backbone": "resnet18",
    "weights": "IMAGENET1K_V1",
    "last_layer": "layer2",
    "native_hw": [224, 224],
    "readout": "spatial_softmax",
    "pca_stats": None,
    "pca_dim": None,
    "precision": "fp16",
}


class ChannelProjection(th.nn.Module):
    """Fixed ``C -> d`` channel PCA as a 1x1 convolution (mean folded into the bias); ``stats`` from VFFE
    ``scripts/fit_feature_stats.py`` (keys ``pca_mean`` (C,), ``pca_components`` (C, C), rows sorted by variance)."""

    def __init__(self, stats_path: str, dim: int):
        super().__init__()
        data = th.load(stats_path, map_location="cpu", weights_only=True)
        weight = data["pca_components"][:dim].clone()
        self.register_buffer("weight", weight[:, :, None, None])
        self.register_buffer("bias", -(weight @ data["pca_mean"]))

    def forward(self, f: th.Tensor) -> th.Tensor:
        return th.nn.functional.conv2d(f.float(), self.weight, self.bias)


def build_camera_model(cfg: dict) -> th.nn.Module:
    """Frozen encoder -> [channel projection] -> readout, in eval mode (the camera side of the VFFE pipeline)."""
    from enc_mem_dec.frozen import TorchvisionResNet
    from enc_mem_dec.readouts import MeanPool, SpatialSoftmax

    cfg = {**DEFAULT_CAMERA_ENCODER, **(cfg or {})}
    encoder = TorchvisionResNet(
        name=cfg["backbone"],
        weights=cfg["weights"],
        last_layer=cfg["last_layer"],
        native_hw=tuple(cfg["native_hw"]),
        precision=cfg["precision"],
    )
    readouts = {
        "spatial_softmax": SpatialSoftmax,
        "mean_pool": MeanPool,
        "flatten": lambda: th.nn.Flatten(1),
        "attention_pool": None,  # learned on the agent side: the camera model ends at the feature map
    }
    if cfg["readout"] not in readouts:
        raise ValueError(
            f"unknown readout '{cfg['readout']}', expected one of {sorted(readouts)}"
        )
    layers = [encoder]
    if cfg["pca_stats"]:
        layers.append(ChannelProjection(cfg["pca_stats"], int(cfg["pca_dim"])))
    if readouts[cfg["readout"]] is not None:
        layers.append(readouts[cfg["readout"]]())
    return th.nn.Sequential(*layers).eval()


@register_env("reacher_vffe")
class ReacherVffeEnv(ReacherEnv):
    DEFAULT_MODALITIES = frozenset(
        {Modality.TCP_POSE, Modality.OBJECT_POSE, Modality.CAMERA_SCENE_RGB}
    )

    def __init__(self, scene: BaseScene, cfg: ExpConfig):
        cfg_encoder = cfg.env_cfg.env_specific_dict.get("camera_encoder")
        self._camera_model = build_camera_model(cfg_encoder).to(cfg.get_device())
        super().__init__(scene=scene, cfg=cfg)

    @classmethod
    def get_default_env_specific_dict(cls) -> dict:
        return {
            **super().get_default_env_specific_dict(),
            "camera_encoder": dict(DEFAULT_CAMERA_ENCODER),
        }

    @th.inference_mode()
    def encode(self, rgb: th.Tensor) -> th.Tensor:
        """``z_t`` of float RGB ``(N, 3, H, W)`` in ``[0, 1]`` (the format of ``get_camera_image``): a vector
        ``(N, d)``, or the feature map ``(N, C, h, w)`` with the ``attention_pool`` readout."""
        frames = (rgb.clamp(0.0, 1.0) * 255.0).round().to(th.uint8)
        z = self._camera_model(frames).float()
        return z if z.ndim == 4 else z.flatten(1)

    def _build_agent_observations(self, obs: TensorDict) -> th.Tensor:
        critic_obs = super()._build_agent_observations(
            obs
        )  # privileged state; also sets extras["critic"]
        self.extras["observations"]["critic"] = critic_obs
        z = self.encode(
            obs[Modality.CAMERA_SCENE_RGB]
        ).clone()  # leave inference mode for the policy update
        # attention_pool: the feature map is its own group, the actor pools it
        if z.ndim == 4:
            self.extras["observations"]["z"] = z
            return obs[Modality.TCP_POSE]
        return th.cat([obs[Modality.TCP_POSE], z], dim=-1)

    def _format_rslrl_observations(self, agent_obs: th.Tensor) -> TensorDict:
        """rsl_rl groups: ``policy`` (TCP pose + z_t) and ``critic`` (privileged state); use
        ``obs_groups: {actor: [policy], critic: [critic]}``. With the ``attention_pool`` readout ``policy`` is the TCP
        pose and the feature map is the group ``z``: ``obs_groups: {actor: [policy, z], critic: [critic]}``."""
        groups = {"policy": agent_obs, "critic": self.extras["observations"]["critic"]}
        if "z" in self.extras["observations"]:
            groups["z"] = self.extras["observations"]["z"]
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)
