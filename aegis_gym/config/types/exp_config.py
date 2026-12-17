from dataclasses import dataclass
from typing import Any, ClassVar

import torch as th

from .bc import BCCfg
from .debug import DebugCfg
from .domain_randomization import DomainRandomizationCfg
from .env import EnvCfg
from .logger import LoggerCfg
from .rl import RLCfg
from .robot import RobotCfg
from .sim import SimCfg


@dataclass(slots=True, frozen=True)
class ExpConfig:
    logger_cfg: LoggerCfg
    rl_cfg: RLCfg
    bc_cfg: BCCfg
    env_cfg: EnvCfg
    sim_cfg: SimCfg
    robot_cfg: RobotCfg
    dr_cfg: DomainRandomizationCfg
    debug_cfg: DebugCfg

    args: Any  # TODO(issue#111) fix the cycle import
    _device: ClassVar["th.device"]

    @classmethod
    def set_device(cls, device: "th.device") -> None:
        cls._device = device

    @classmethod
    def get_device(cls) -> "th.device":
        return cls._device
