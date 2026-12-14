"""经典VVC任务配置；容量/相别由DSS提供，时序与物理执行复用公共层。"""

from dataclasses import dataclass, field
from typing import Any, Optional
import math
from envs.grid_common.config import DataConfig, validate_operation


@dataclass
class VVCConfig:
    system_name: str = "13Bus"
    dss_folder: str | None = None
    dss_file: str = "network.dss"
    overlays: list[str] = field(default_factory=list)
    max_episode_steps: int = 24
    seed: int = 123456
    data: DataConfig = field(default_factory=lambda: DataConfig(step_seconds=3600))
    reg_act_num: int = 33
    bat_act_num: int | float = 33
    voltage_min: float = 0.95
    voltage_max: float = 1.05
    # 电压计量口径：phase_to_neutral（默认相电压 p.u.）或 line_to_line（AB/BC/CA 线间相量 p.u.，适用于 IEEE 37 等 Delta 馈线）
    voltage_basis: str = "phase_to_neutral"
    # 物理求解失败（如恒功率负荷电压崩溃）时的终止惩罚；必须大于剩余步数
    # 的最好累计奖励，防止智能体主动制造崩溃逃避损耗惩罚。
    divergence_penalty: float = 10000.0
    state_type: str = "EP"
    # 关键母线观测投影：显式名单或设备邻域二选一；None 保持全母线展开。
    observation_buses: list[str] | None = None
    observation_neighborhood: int | None = None
    # 精简状态读取（大规模推荐；观测逐位等价，info 支路统计/平衡校验为 None）
    light_state_read: bool = False
    # 局部 actor 观测（CTDE）：global=旧行为；local=自身母线/状态/k 跳邻域摘要，
    # 集中 critic 状态保持全网观测。local 模式下 observation_buses/neighborhood
    # 投影仍作用于 critic 状态。
    # SMART-DS 真实逐设备时序（episode=天，96×15min；train/validation 按天
    # 留出）：{case, entry, train_days: [..], validation_days: [..], split}。
    # 设置后忽略合成 data 场景；与 data.step_seconds=900 同时使用。
    smartds_series: Optional[dict] = None
    observation_mode: str = "global"
    local_observation_neighborhood: int = 1
    power_w: float = 10.0
    cap_w: float = 0.0303
    reg_w: float = 0.0303
    soc_w: float = 0.0
    dis_w: float = 0.1818
    continuous_storage_only: bool = False
    components: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        validate_operation(self)
        if self.components:
            from envs.grid_common.components.protocol import ComponentSpec

            seen_ids = set()
            for item in self.components:
                spec = ComponentSpec.from_mapping(item)
                if spec.id in seen_ids:
                    raise ValueError(f"components 包含重复 id：{spec.id!r}")
                seen_ids.add(spec.id)
        if self.continuous_storage_only and self.bat_act_num != math.inf:
            raise ValueError("continuous_storage_only 需要 bat_act_num=.inf")
        for key in ("power_w", "cap_w", "reg_w", "soc_w", "dis_w"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key}必须为非负有限值")

    @classmethod
    def from_env_args(cls, values):
        from utils.config_validation import legacy_env_config

        return legacy_env_config(cls, values)
