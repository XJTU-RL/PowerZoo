"""DerVVC 配置定义集中在此；文件读取、生成数据与仿真均不在这里执行。"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Union
import math

from envs.grid_common.config import DataConfig, GROUPS, validate_operation


@dataclass
class RewardWeights:
    """奖励权重配置"""

    power_loss: float = 1.0  # 功率损耗权重
    capacitor: float = 0.0303  # 电容器切换权重
    regulator: float = 0.0303  # 调压器调节权重
    battery_soc: float = 0.0  # 电池SOC权重
    battery_discharge: float = 0.303  # 电池放电权重
    pv_control: float = 0.0606  # 光伏控制权重

    control: float = 0.5
    pv: float = 0.8
    action_smoothing: float = 0.3

    def to_dict(self) -> Dict[str, float]:
        """转换为旧格式字典（兼容性）"""
        return {
            "power_w": self.power_loss,
            "cap_w": self.capacitor,
            "reg_w": self.regulator,
            "soc_w": self.battery_soc,
            "dis_w": self.battery_discharge,
            "pv_w": self.pv_control,
        }


@dataclass
class DerVVCConfig:
    """仅声明已实现且有实际消费者的参数；正式入口严格拒绝未知字段。"""

    env_name: str = "34Bus_pv"
    system_name: str = "34Bus_PV"
    dss_folder: Optional[str] = None
    dss_file: str = "network.dss"
    max_episode_steps: int = 360
    seed: int = 123456
    data: DataConfig = field(default_factory=DataConfig)

    # 设备动作：电容器固定为物理二状态；调压器只支持离散档位。
    reg_act_num: int = 33
    bat_act_num: Union[int, float] = 33
    pv_act_num: Union[int, float] = float("inf")
    pv_control_enabled: bool = True
    # PV 控制权（SMART-DS 引入；legacy 保持 pv_control_enabled 布尔语义）：
    # rl=只控 pv_control_devices（缺省全部），探测限接管名单且探测后恢复；
    # fixed=不控不探测不写；legacy=全量探测且保持探测设定（旧行为）。
    pv_control_mode: str = "legacy"
    pv_control_devices: Optional[list[str]] = None
    pv_action_mode: str = "pq"  # pq=有功分数+无功；q_only=仅无功（需连续）
    # 精简状态读取（大规模训练推荐）：观测逐位等价（测试锁定），info 的
    # 支路统计与全网平衡校验为 None，完整轨迹/评估走完整读取。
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
    svg_elements: list[str] = field(default_factory=list)
    components: list[dict[str, Any]] = field(default_factory=list)
    pv_plan: Optional[str] = None
    reward_weights: RewardWeights = field(default_factory=RewardWeights)
    voltage_min: float = 0.95
    voltage_max: float = 1.05
    # 物理求解失败（如恒功率负荷电压崩溃）时的终止惩罚；必须大于剩余步数
    # 的最好累计奖励，防止智能体主动制造崩溃逃避损耗惩罚。
    divergence_penalty: float = 10000.0
    state_type: str = "EP"
    # 关键母线观测投影：显式名单或设备邻域二选一；None 保持全母线展开。
    observation_buses: Optional[list[str]] = None
    observation_neighborhood: Optional[int] = None

    use_cmdp: bool = True
    use_lagrangian_reward: bool = False
    voltage_threshold: float = 0.02
    power_base: float = 0.02
    use_action_smoothing: bool = True
    lambda_init: float = 1.0
    lambda_lr: float = 0.001
    target_cost: float = 0.01
    lambda_max: float = 100.0
    lambda_min: float = 0.0
    lambda_update_strategy: str = "standard"
    lambda_momentum: float = 0.0
    lambda_adaptive_lr: bool = False

    def __post_init__(self):
        validate_operation(self)
        if len(set(self.svg_elements)) != len(self.svg_elements) or any(
            not element.startswith("Generator.") or len(element) <= len("Generator.")
            for element in self.svg_elements
        ):
            raise ValueError("svg_elements需要不重复的Generator原生元件ID")
        if self.components:
            from envs.grid_common.components.protocol import ComponentSpec

            seen_ids = set()
            for item in self.components:
                spec = ComponentSpec.from_mapping(item)
                if spec.id in seen_ids:
                    raise ValueError(f"components 包含重复 id：{spec.id!r}")
                seen_ids.add(spec.id)
        n = self.pv_act_num
        if n != math.inf and (not math.isfinite(n) or n < 2 or int(n) != n):
            raise ValueError("pv_act_num必须是>=2的整数或.inf")
        if self.pv_control_mode not in ("legacy", "rl", "fixed"):
            raise ValueError("pv_control_mode必须是legacy/rl/fixed")
        if self.pv_action_mode not in ("pq", "q_only"):
            raise ValueError("pv_action_mode必须是pq/q_only")
        if self.pv_action_mode == "q_only" and self.pv_act_num != math.inf:
            raise ValueError("q_only需要连续动作空间（pv_act_num=.inf）")
        for name, value in asdict(self.reward_weights).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"reward_weights.{name}必须为非负有限值")
        for name in (
            "power_base",
            "voltage_threshold",
            "lambda_min",
            "lambda_init",
            "lambda_max",
            "lambda_lr",
            "lambda_momentum",
            "target_cost",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name}必须为有限值")
        if (
            self.power_base <= 0
            or not 0 <= self.voltage_threshold < 1
            or self.target_cost < 0
        ):
            raise ValueError("网损基准、电压死区或target_cost无效")
        if not 0 <= self.lambda_min <= self.lambda_init <= self.lambda_max:
            raise ValueError("lambda_min/init/max的顺序无效")
        if self.lambda_lr < 0 or not 0 <= self.lambda_momentum < 1:
            raise ValueError("lambda_lr或momentum无效")
        if self.lambda_update_strategy not in ("standard", "augmented", "adaptive"):
            raise ValueError("未知lambda更新策略")
        if self.use_lagrangian_reward and not self.use_cmdp:
            raise ValueError("拉格朗日奖励要求启用use_cmdp，不能静默失去电压惩罚")

    @property
    def RBP_act_num(self):
        return self.reg_act_num, self.bat_act_num, self.pv_act_num

    def to_info_dict(self):
        # 只兼容旧奖励调用；正式运行直接消费本配置对象。
        return {
            **asdict(self),
            **self.reward_weights.to_dict(),
            "voltage_range": (self.voltage_min, self.voltage_max),
            "pv_control": self.pv_control_enabled,
        }

    @classmethod
    def from_dict(cls, values):
        return cls.from_env_args(values)

    @classmethod
    def from_env_args(cls, values):
        from utils.config_validation import build_dataclass, normalize_env

        return build_dataclass(cls, normalize_env(values, "der_vvc"))
