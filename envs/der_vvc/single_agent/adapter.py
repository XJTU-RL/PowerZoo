"""DerVVC集中控制入口，共用物理内核和设备动作适配器。"""

from pathlib import Path
from envs.grid_common.adapters import CentralizedAdapter
from envs.der_vvc.base_env.env_config import DerVVCConfig
from envs.der_vvc.base_env.runtime_env import Env


class SingleAgentVVCEnv(CentralizedAdapter):
    def __init__(self, config, action_space_type="continuous", folder_path=None):
        if not isinstance(config, DerVVCConfig):
            raise TypeError("请使用公共ConfigLoader/DerVVCConfig")
        super().__init__(
            Env(str(folder_path or Path(__file__).resolve().parents[3]), config),
            action_space_type,
        )
